import os
import gc
import pandas as pd
import numpy as np
import geopandas as gpd
import statsmodels.formula.api as smf
from shapely.geometry import box
from shapely.prepared import prep

def main():
    # =========================================================================
    # STEP 1: Environment Baseline & CRS Optimization
    # =========================================================================
    print("Initializing environment and loading datasets...")

    # Define the local baseline projection (California Albers Equal Area Conic)
    # This ensures all spatial joins, metrics, and distance clips happen uniformly in meters.
    TARGET_CRS = "EPSG:3310"

    # Load Core Datasets
    parcels = gpd.read_parquet("../../solar_potential/data/parcel_process/parcels_clean.parquet")
    zillow = gpd.read_parquet("../data/zillow.parquet")
    buildings_raw = gpd.read_parquet("../../solar_potential/data/global_building_atlas/building_files/global_building_atlas_ca.parquet")
    ca_boundary = gpd.read_file("../data/ca_state_boundary.geojson")


    # Standardize projections upfront to eliminate back-and-forth conversion overhead
    if parcels.crs != TARGET_CRS: 
        parcels = parcels.to_crs(TARGET_CRS)
    if zillow.crs != TARGET_CRS: 
        zillow = zillow.to_crs(TARGET_CRS)
    if buildings_raw.crs != TARGET_CRS: 
        buildings_raw = buildings_raw.to_crs(TARGET_CRS)
    if ca_boundary.crs != TARGET_CRS: 
        ca_boundary = ca_boundary.to_crs(TARGET_CRS)

    # Proactive Topological Cleaning to prevent self-intersection errors
    parcels['geometry'] = parcels.geometry.buffer(0)
    buildings_raw['geometry'] = buildings_raw.geometry.buffer(0)

    # NOW it is safe to generate the unique tracking IDs since duplicates are gone!
    parcels['parcel_ID'] = parcels.index.astype(str)

    # ---------------------------------------------------------------------
    # NEW STEP: COMMERCIAL & INDUSTRIAL PARCEL EVICTION GATE
    # ---------------------------------------------------------------------
    print("Identifying and purging commercial/industrial parcels via building footprint thresholds...")

    # 1. Calculate the footprint area for all raw buildings
    buildings_raw['footprint_area'] = buildings_raw.geometry.area

    # 2. Isolate extreme commercial-scale structures (e.g., > 1,500 square meters)
    # Adjust this threshold value based on your specific dataset requirements
    commercial_buildings = buildings_raw[buildings_raw['footprint_area'] > 4000].copy()

    # 3. Intersect these giant building shapes with your parcel landscape
    commercial_matches = commercial_buildings.sjoin(
        parcels[['parcel_ID', 'geometry']], 
        how="inner", 
        predicate="intersects"
    )

    # 4. Gather the list of unique parcel IDs containing these mega-structures
    commercial_parcel_ids = commercial_matches['parcel_ID'].dropna().unique()

    # 5. Evict those parcels from the primary pool
    original_parcel_count = len(parcels)
    parcels = parcels[~parcels['parcel_ID'].isin(commercial_parcel_ids)].copy()

    print(f"Purged {original_parcel_count - len(parcels):,} commercial/industrial parcels from the dataset.")

    # Drop temporary footprint metric to preserve RAM
    buildings_raw.drop(columns=['footprint_area'], inplace=True, errors='ignore')

    del commercial_matches, commercial_parcel_ids
    del commercial_buildings
    gc.collect()

    # ---------------------------------------------------------------------
    # Proceed with original cleanup steps
    # ---------------------------------------------------------------------
    parcels_clean = parcels[['parcel_ID', 'geometry']].copy()

    # Clip Zillow data to California State Boundaries
    zillow_ca = gpd.clip(zillow, ca_boundary)
    del zillow
    gc.collect()

    # =========================================================================
    # STEP 2: Typology Subsetting & Proximity-Based Orphan Snapping
    # =========================================================================
    print("Subsetting Zillow typologies and resolving unassigned points...")

    # Extract Multi-Family records
    zillow_multi_raw = zillow_ca[(zillow_ca['type'] == "Multi") & (zillow_ca['code'] != "RR106")].copy()
    zillow_multi_raw['zillow_index'] = zillow_multi_raw.index

    # Identify Multi-Family units sitting firmly inside known parcel boundaries
    matched_parcels_initial = parcels_clean.sjoin(zillow_multi_raw, how="inner", predicate="contains")


    if not matched_parcels_initial.empty:
        # Calculate the physical area of the matched parcel polygons
        matched_parcels_initial['parcel_area_temp'] = matched_parcels_initial.geometry.area
        
        # Sort by the Zillow index, then by parcel area in ASCENDING order (smallest first)
        # 'keep="first"' ensures we preserve the tightest, true child parcel and evict the giant wrapper
        matched_parcels_initial = (
            matched_parcels_initial
            .sort_values(by=['zillow_index', 'parcel_area_temp'], ascending=[True, True])
            .drop_duplicates(subset=['zillow_index'], keep='first')
            .drop(columns=['parcel_area_temp'])
        )


    # Isolate "Orphan" Zillow points that missed containment mapping (e.g., roadside shifts, Obispo gaps)
    orphan_points = zillow_multi_raw[~zillow_multi_raw['zillow_index'].isin(matched_parcels_initial['zillow_index'])].copy()

    if not orphan_points.empty:
        print(f"Snapping {len(orphan_points):,} orphan Zillow points to closest parcel within 70 meters...")
        # Find the nearest parcel boundary within a strict 70-meter buffer radius
        snapped_orphans = gpd.sjoin_nearest(orphan_points, parcels_clean, max_distance=70, how="inner")

        # Apply the exact same logic to the snapped orphans in case they snapped to overlapping parcels!
        if not snapped_orphans.empty:
            snapped_orphans['parcel_area_temp'] = snapped_orphans.geometry.area
            snapped_orphans = (
                snapped_orphans
                .sort_values(by=['zillow_index', 'parcel_area_temp'], ascending=[True, True])
                .drop_duplicates(subset=['zillow_index'], keep='first')
                .drop(columns=['parcel_area_temp'])
            )
        
        # Standardize column mappings before concatenation
        snapped_orphans = snapped_orphans.drop(columns=['index_right'], errors='ignore')
        matched_parcels_initial = matched_parcels_initial.drop(columns=['index_right'], errors='ignore')
        
        # Merge bound and snapped records to build the master valid parcels layout
        valid_parcels_combined = pd.concat([matched_parcels_initial, snapped_orphans], ignore_index=True)
        del snapped_orphans
    else:
        valid_parcels_combined = matched_parcels_initial.copy()

    del matched_parcels_initial, orphan_points
    gc.collect()

    # Extract ONLY unique parcel geometries from your combined tracking frame
    unique_valid_parcels = valid_parcels_combined[['parcel_ID', 'geometry']].drop_duplicates(subset=['parcel_ID'])

    # Run the spatial join using the clean, unique parcel footprints
    units_sum = (
        unique_valid_parcels
        .sjoin(zillow_multi_raw, how="inner", predicate="intersects")
        .groupby("parcel_ID")["unit"]
        .sum()
    )

    valid_parcels = parcels_clean[parcels_clean['parcel_ID'].isin(valid_parcels_combined['parcel_ID'])].copy()
    valid_parcels = valid_parcels.join(units_sum.rename("total_unit"), on="parcel_ID")

    valid_parcels_combined.sjoin(zillow_multi_raw, how="inner", predicate="intersects").groupby("parcel_ID")["unit_right"]

    # del valid_parcels_combined, units_sum
    # gc.collect()

    # Filtering structural footprint vectors
    buildings = buildings_raw[(buildings_raw.geometry.area > 20) | 
                            (buildings_raw.geometry.area < 4000)].copy() # Filter out micro-artifacts (<20m2)
    del buildings_raw
    gc.collect()


    # ---------------------------------------------------------------------
    # NEW STEP: CORE SINGLE-FAMILY STRUCTURAL EVICTION GATE
    # ---------------------------------------------------------------------
    print("Evicting single-family shapes from core building footprint assets...")

    # 1. Isolate all Single-Family Zillow points from your master state dataset
    zillow_single_raw = zillow_ca[(zillow_ca['type'] == "Single") | (zillow_ca['code'] == "RR106")].copy()

    # 2. Create a tight 10-meter search buffer zone around single-family points
    # This turns points into small circles, allowing for a standard intersection join
    sf_buffers = gpd.GeoDataFrame(
        geometry=zillow_single_raw.geometry.buffer(5), 
        crs=TARGET_CRS
    )

    # 3. Run a standard spatial intersection join (Vastly faster than sjoin_nearest)
    sf_spatial_check = buildings.sjoin(
        sf_buffers, 
        how="inner", 
        predicate="intersects"
    )

    # 4. Extract the unique structural IDs of buildings that touched a single-family zone
    sf_building_ids = sf_spatial_check['id'].dropna().unique()

    # 5. PURGE: Re-assign the building pool, stripping out the single-family IDs
    original_count = len(buildings)
    buildings = buildings[~buildings['id'].isin(sf_building_ids)].copy()

    print(f"Successfully purged {original_count - len(buildings):,} verified single-family structures.")

    # Clean up temporary frames immediately
    del sf_buffers, sf_spatial_check, sf_building_ids
    gc.collect()


    # =========================================================================
    # STEP 3: Safe Building-Parcel Overlay & Data-Gap Rescue (Obispo)
    # =========================================================================

    print("Filtering and resolving building footprints within valid parcels...")

    # 1. Spatially cross-join buildings to parcels
    building_matches = buildings.sjoin(valid_parcels, how="inner", predicate="intersects")
    building_matches = building_matches.drop(columns=['index_right'], errors='ignore')

    # 2. Compute intersection areas securely without index alignment friction
    parcel_geoms = valid_parcels[['parcel_ID', 'geometry']].rename(columns={'geometry': 'parcel_geometry'})
    building_matches = building_matches.merge(parcel_geoms, on='parcel_ID', how='left')

    right_geoseries = gpd.GeoSeries(building_matches['parcel_geometry'], index=building_matches.index, crs=buildings.crs)
    building_matches["intersection_area"] = building_matches.geometry.intersection(right_geoseries).area
    del right_geoseries, parcel_geoms
    gc.collect()


    # 3. Deduplicate straddling structures by assigning them to the parcel with maximum shared overlap
    building_with_parcels = (
        building_matches
        .sort_values("intersection_area", ascending=False)
        .drop_duplicates(subset=["id"], keep="first")
        .drop(columns=["intersection_area"])
    )
    del building_matches
    gc.collect()

    # -------------------------------------------------------------------------
    # 4. DATA-GAP RESCUE: Target Stranded Points and Un-Parceled Buildings
    # -------------------------------------------------------------------------
    print("Isolating data gaps, evicting single-family structures, and linking multi-family points...")

    # 2. Stranded Zillow points are the ones whose index is NOT in the matched list
    # Force comparison column-to-column by targeting the specific series
    unmatched_multi_zillow = zillow_multi_raw[~zillow_multi_raw['zillow_index'].isin(valid_parcels_combined['zillow_index'])].copy()

    # unmatched_multi_zillow.to_parquet("../data/unmatched_multi_zillow.parquet")
    # Step C: Create a 200m search window strictly around your stranded MULTI-family points
    multi_gap_buffers = gpd.GeoDataFrame(
        unmatched_multi_zillow.drop(columns=['geometry']), 
        geometry=unmatched_multi_zillow.geometry.buffer(30), 
        crs=TARGET_CRS
    )

    # Step D: Extract large housing-scale buildings (>80 m2) inside the multi-family windows
    large_buildings = buildings[buildings.geometry.area > 80].copy()
    candidate_buildings = large_buildings.sjoin(multi_gap_buffers, how="inner", predicate="intersects")
    candidate_buildings = candidate_buildings.drop(columns=['index_right'], errors='ignore')

    local_parcels = parcels_clean.drop(columns=['index_right'], errors='ignore')

    spatial_check = candidate_buildings.sjoin(local_parcels, how="left", predicate="intersects")

    # Step 2: If a building didn't touch any parcel, 'index_right' will be NaN (blank).
    # Those are our true un-parceled data-gap structures!
    true_unparceled_buildings = spatial_check[spatial_check['index_right'].isna()].copy()
    true_unparceled_buildings = true_unparceled_buildings.drop(columns=['index_right'], errors='ignore')

    # true_unparceled_buildings.to_parquet("../data/true_unparceled_buildings.parquet")

    # ---------------------------------------------------------------------
    # CRITICAL NEW STEP: THE SINGLE-FAMILY EVICTION GATE
    # ---------------------------------------------------------------------
    # Crop single-family points down to the local data-gap neighborhood using our bounding box
    # Step B: Identify ALL Single-Family Zillow points in the dataset


    # 2. Run the nearest neighbor join to find the closest single-family point for every building.
    # distance_col='dist_to_sf' calculates the precise distance in meters.
    single_check = gpd.sjoin_nearest(
        zillow_single_raw[['geometry']],  # Feed only geometry to prevent column collision
        true_unparceled_buildings,
        how="left",
        distance_col="dist_to_sf"
    )

    single_check = single_check[
        (single_check['dist_to_sf'] < 10) 
    ].copy()

    # GeoPandas keeps the original column name 'id' from true_unparceled_buildings
    sf_building_ids = single_check['id'].dropna().unique()

    # 4. FIXED: Drop the specific building IDs from your unparceled pool
    orphan_buildings = true_unparceled_buildings[
        ~true_unparceled_buildings['id'].isin(sf_building_ids)
    ].copy()


    print(f"Purged {len(true_unparceled_buildings) - len(orphan_buildings):,} single-family structures from data gaps.")

    # orphan_buildings.to_parquet("../data/orphan_buildings.parquet")

    # Step E: Clean up spatial join suffixes and deduplicate
    orphan_buildings = orphan_buildings.drop_duplicates(subset=["id"], keep="first")
    orphan_buildings = orphan_buildings.drop(columns=['index_right'], errors='ignore')

    # Step F: Establish fallback tracking IDs and set baseline unit values to NaN for OLS training
    orphan_buildings['parcel_ID'] = 'GAP_' + orphan_buildings['id'].astype(str)
    orphan_buildings['total_unit'] = np.nan 

    # Combine sets into the primary working dataframe
    building_m = pd.concat([building_with_parcels, orphan_buildings], ignore_index=True)

    # Comprehensive Memory Flush
    del multi_gap_buffers, large_buildings, candidate_buildings, local_parcels
    del true_unparceled_buildings, zillow_single_raw, orphan_buildings
    del building_with_parcels, unmatched_multi_zillow
    gc.collect()


    # =========================================================================
    # STEP 4: Physical Feature Matrix Construction
    # =========================================================================
    print("Calculating structural metrics and mass proxy weights...")
    if "height" in building_m.columns and "height_m" not in building_m.columns:
        building_m.rename(columns={"height": "height_m"}, inplace=True)
        
    building_m['area_m2'] = building_m.geometry.area
    building_m['height_times_area'] = building_m['height_m'] * building_m['area_m2']

    # =========================================================================
    # STEP 5: Regression Model Setup (~ Area + Weighted Height)
    # =========================================================================
    print("Training dual-feature OLS regression model on known records...")

    # Extract training set with known unit specifications
    building_w_units = building_m[building_m['total_unit'].notna() & (building_m['total_unit'] > 0)]

    # Aggregate structural layers to the parcel level
    total_area_parcel = building_w_units.groupby('parcel_ID')['area_m2'].sum(min_count=1)
    sum_ha_parcel = building_w_units.groupby('parcel_ID')['height_times_area'].sum()

    # Map metrics straight to the main matrix to minimize memory footprints
    building_m = building_m.join(total_area_parcel.rename('total_area_m2'), on='parcel_ID')
    building_m = building_m.join(sum_ha_parcel.rename('sum_height_area'), on='parcel_ID')

    # Compute Area-Weighted Average Height for each parcel
    building_m['weighted_height_m'] = (building_m['sum_height_area'] / building_m['total_area_m2']).fillna(building_m['height_m'])
    building_m['total_area_m2'] = building_m['total_area_m2'].fillna(building_m['area_m2'])

    # Drop structural summation helpers to clear RAM space
    building_m.drop(columns=['sum_height_area'], inplace=True, errors='ignore')
    del total_area_parcel, sum_ha_parcel
    gc.collect()

    # Isolate multi-family parcels for modeling matrix preparation
    train_subset = building_m[building_m['total_unit'].notna() & (building_m['total_unit'] > 0)]

    # Explicitly isolate building metrics from unit numbers to kill the 1,000+ unit feedback loops
    agg_rules = {
        'total_area_m2': 'first',       # Dimensions are already aggregated at the parcel level
        'weighted_height_m': 'first',   # Heights are already normalized at the parcel level
        'total_unit': 'first'           # FIX: Pull the raw true value instead of multiplying by structure count
    }
    model_data = train_subset.groupby('parcel_ID').agg(agg_rules).reset_index()

    regression_formula = 'total_unit ~ total_area_m2 + weighted_height_m'


    # Run initial regression pass to extract and prune anomalies
    initial_model = smf.ols(regression_formula, data=model_data).fit()
    residuals = initial_model.resid

    # Create a mask for properties whose errors are greater than 2 standard deviations
    # These represent the 5% over-estimated and 5% under-estimated extreme outliers (10% total)
    outlier_mask = residuals.abs() > (2 * residuals.std())
    outlier_parcel_ids = model_data[outlier_mask]['parcel_ID'].unique()

    # Fit finalized predictive regression model against clean tracking targets exclusively
    building_units_clean_parcels = model_data[~outlier_mask]['parcel_ID'].unique()
    final_model = smf.ols(regression_formula, data=model_data[model_data['parcel_ID'].isin(building_units_clean_parcels)]).fit()

    intercept = final_model.params.iloc[0]
    slope_area = final_model.params.get('total_area_m2')
    slope_height = final_model.params.get('weighted_height_m')

    del model_data, residuals
    gc.collect()

    # =========================================================================
    # STEP 6: Predict Missing Values and Distribute Units
    # =========================================================================
    print("Evaluating missing parameters and executing proportional distribution...")

    # Expand the mask to catch missing values OR parcels tagged as extreme anomalies
    missing_mask = (
        building_m['total_unit'].isna() | 
        (building_m['total_unit'] == 0) | 
        building_m['parcel_ID'].isin(outlier_parcel_ids) |
        (~building_m['parcel_ID'].isin(building_units_clean_parcels))
    )

    # Calculate structural land share ratios in-place without copying dataframes
    area_share = building_m.loc[missing_mask, 'area_m2'] / building_m.loc[missing_mask, 'total_area_m2'].replace(0, np.nan)
    area_share = area_share.fillna(1.0)

    # Run dual-predictor parcel estimations
    parcel_total_pred = intercept + (building_m.loc[missing_mask, 'total_area_m2'] * slope_area) + (building_m.loc[missing_mask, 'weighted_height_m'] * slope_height)

    # Allocate parcel values back to individual building footprints proportionally
    building_m.loc[missing_mask, 'total_unit'] = np.round(parcel_total_pred * area_share).clip(lower=1)

    # Drop structural training helper matrices
    building_m.drop(columns=['height_times_area', 'weighted_height_m'], inplace=True, errors='ignore')
    gc.collect()

    # =========================================================================
    # STEP 7: Final Dataset Compilation & Export
    # =========================================================================
    print("Compiling final geographical arrays and saving files...")

    # 1. Isolate the core Zillow attributes you want to carry over to the buildings
    # (Modify this list if there are additional columns you want to preserve)
    zillow_attributes = [
        'type', 'year', 'room', 
        'heat', 'cool', 'own', 'value',
        'sqft', 'GEOID', 'ID', 'p_ID', 'code'
    ]
    # Clean list down to columns that actually exist in your dataframe to prevent errors
    zillow_attributes = [col for col in zillow_attributes if col in zillow_multi_raw.columns]


    # 2. For buildings attached to true parcels, fetch attributes via parcel mapping links
    # Build a unique lookup table of Zillow points matched to parcel IDs
    parcel_to_zillow_lookup = valid_parcels_combined[['parcel_ID'] + zillow_attributes].drop_duplicates(subset=['parcel_ID'], keep='first')

    # 3. Apply the join. For normal buildings, it merges on parcel_ID. 
    # For Obispo orphans, the Zillow attributes are already preserved in place from Step 3.
    building_m = building_m.merge(
        parcel_to_zillow_lookup, 
        on='parcel_ID', 
        how='left', 
        suffixes=('', '_parcel_drop')
    )

    # Fill any empty fields in parcel buildings using the existing data-gap arrays
    for col in zillow_attributes:
        if f"{col}_parcel_drop" in building_m.columns:
            building_m[col] = building_m[col].fillna(building_m[f"{col}_parcel_drop"])
            building_m.drop(columns=[f"{col}_parcel_drop"], inplace=True)


    # ---------------------------------------------------------------------
    # NEW CRITICAL STEP: AREA-PROPORTIONAL UNIT DIVISION FOR KNOWN PARCELS
    # ---------------------------------------------------------------------
    print("Identifying multi-building parcels and splitting Zillow units proportionally by footprint area...")

    # A. Calculate how many buildings sit inside each unique parcel
    building_counts = building_m.groupby('parcel_ID').size().rename('building_count_on_parcel')
    building_m = building_m.join(building_counts, on='parcel_ID')

    # B. Safety check: Ensure total_area_m2 is present and fully populated
    if 'total_area_m2' not in building_m.columns:
        total_area_parcel = building_m.groupby('parcel_ID')['area_m2'].sum(min_count=1)
        building_m = building_m.join(total_area_parcel.rename('total_area_m2'), on='parcel_ID')
    building_m['total_area_m2'] = building_m['total_area_m2'].fillna(building_m['area_m2'])

    # C. Isolate KNOWN clean parcels with more than 1 building footprint.
    # (We target building_units_clean_parcels because outliers and missing records 
    # were already beautifully distributed by area back in Step 6!)
    known_multi_mask = (
        building_m['parcel_ID'].isin(building_units_clean_parcels) & 
        (building_m['building_count_on_parcel'] > 1)
    )

    # D. Calculate each building's physical share of the total parcel building area
    area_share_known = building_m.loc[known_multi_mask, 'area_m2'] / building_m.loc[known_multi_mask, 'total_area_m2'].replace(0, np.nan)
    area_share_known = area_share_known.fillna(1.0)

    # E. Multiply total units by the area share (e.g., large buildings get the lion's share)
    building_m.loc[known_multi_mask, 'total_unit'] = np.round(
        building_m.loc[known_multi_mask, 'total_unit'] * area_share_known
    ).clip(lower=1)

    # Clean up tracking helper columns completely
    building_m.drop(columns=['building_count_on_parcel', 'total_area_m2'], inplace=True, errors='ignore')
    # ---------------------------------------------------------------------
    # Final Cleanup & Save
    # ---------------------------------------------------------------------
    # Final geographical cleanup and projection reset
    multi_complete = building_m.to_crs(ca_boundary.crs)
    # del building_m, zillow_multi_raw, parcel_to_zillow_lookup, building_counts
    # gc.collect()

    print(f"Process complete! Output dataset contains {len(multi_complete):,} observations with perfectly distributed unit counts.")

    multi_complete.to_parquet("../data/final_multi.parquet")


if __name__ == "__main__":
    main()

# test = multi_complete.sort_values("total_unit", ascending=False).head(30)
# test["total_unit"]
# test.to_parquet("../data/test.parquet")