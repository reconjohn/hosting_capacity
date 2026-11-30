import os
import gc
import pandas as pd
import numpy as np
import geopandas as gpd
import statsmodels.formula.api as smf

def main():
    print("Initializing environment and loading datasets...")
    TARGET_CRS = "EPSG:3310"

    # 1. Load the Boundary & Tracker files first (low memory footprints)
    ca_boundary = gpd.read_file("../data/ca_state_boundary.geojson")
    zillow = gpd.read_parquet("../../Feeder/data/zillow.parquet")
    sf_condo_properties = gpd.read_parquet("../data/final_joined_properties.parquet")

    # Standardize projections upfront
    for gdf in [zillow, sf_condo_properties, ca_boundary]:
        if gdf.crs != TARGET_CRS:
            gdf.to_crs(TARGET_CRS, inplace=True)

    # Fast Coordinate Filter for Zillow Multi Points
    minx, miny, maxx, maxy = ca_boundary.total_bounds
    zillow_ca = zillow.cx[minx:maxx, miny:maxy].copy()
    del zillow
    gc.collect()

    print("Subsetting Zillow multi-family typologies...")
    zillow_multi_raw = zillow_ca[(zillow_ca['type'] == "Multi") & (zillow_ca['code'] != "RR106")].copy()
    zillow_multi_raw['zillow_index'] = zillow_multi_raw.index

    # ---------------------------------------------------------------------
    # STEP 1: MEMORY-SAFE STREAMING PARCEL LOADER WITH SPATIAL EXCLUSION
    # ---------------------------------------------------------------------
    print("Executing memory-safe spatial parcel filter...")
    
    parcels = gpd.read_parquet(
        "../../parcel_process/derived/parcels_clean.parquet"
    )
    
    if parcels.crs != TARGET_CRS:
        parcels.to_crs(TARGET_CRS, inplace=True)
        
    parcels['geometry'] = parcels.geometry.make_valid()

    parcels['parcel_ID'] = parcels.index.astype(str)

    print(f"Loaded {len(parcels):,} candidate parcels inside active multi-family bounding box.")

    # Spatial Eviction Gate using 'contains' for centroid points
    print("Purging single-family and condo parcels via spatial containment check...")
    # 'contains' checks if the parcel polygon fully wraps around the sf_condo centroid point
    sf_condo_matches = parcels.sjoin(sf_condo_properties[['geometry']], how="inner", predicate="contains")
    sf_condo_parcel_ids = sf_condo_matches['parcel_ID'].unique()
    
    # Drop single-family/condo parcels entirely
    parcels = parcels[~parcels['parcel_ID'].isin(sf_condo_parcel_ids)].copy()
    print(f"Purged {len(sf_condo_parcel_ids):,} single-family/condo parcels. {len(parcels):,} parcels remaining.")
    
    del sf_condo_properties, sf_condo_matches, sf_condo_parcel_ids
    gc.collect()

    parcels_clean = parcels[['parcel_ID', 'geometry']].copy()

    # ---------------------------------------------------------------------
    # STEP 2: Point Assignment
    # ---------------------------------------------------------------------
    print("Linking multi-family points to clean parcels...")
    matched_initial = parcels_clean.sjoin(zillow_multi_raw, how="inner", predicate="contains")

    if not matched_initial.empty:
        matched_initial['parcel_area_temp'] = matched_initial.geometry.area
        matched_initial = (
            matched_initial
            .sort_values(by=['zillow_index', 'parcel_area_temp'], ascending=[True, True])
            .drop_duplicates(subset=['zillow_index'], keep='first')
        )

    # Resolve Orphans
    orphan_points = zillow_multi_raw[~zillow_multi_raw['zillow_index'].isin(matched_initial['zillow_index'])].copy()
    
    if not orphan_points.empty:
        print(f"Snapping {len(orphan_points):,} orphan Zillow points within 70 meters...")
        snapped_orphans = gpd.sjoin_nearest(orphan_points, parcels_clean, max_distance=70, how="inner")
        if not snapped_orphans.empty:
            snapped_orphans['parcel_area_temp'] = snapped_orphans.geometry.area
            snapped_orphans = (
                snapped_orphans
                .sort_values(by=['zillow_index', 'parcel_area_temp'], ascending=[True, True])
                .drop_duplicates(subset=['zillow_index'], keep='first')
            )
        
        matched_initial = matched_initial.drop(columns=['index_right', 'parcel_area_temp'], errors='ignore')
        snapped_orphans = snapped_orphans.drop(columns=['index_right', 'parcel_area_temp'], errors='ignore')
        valid_links_combined = pd.concat([matched_initial, snapped_orphans], ignore_index=True)
    else:
        valid_links_combined = matched_initial.drop(columns=['parcel_area_temp'], errors='ignore').copy()

    del matched_initial, orphan_points
    gc.collect()

    # Aggregate units from memory map
    units_sum = valid_links_combined.groupby("parcel_ID")["unit"].sum()
    valid_parcels = parcels_clean[parcels_clean['parcel_ID'].isin(valid_links_combined['parcel_ID'])].copy()
    valid_parcels = valid_parcels.join(units_sum.rename("total_unit"), on="parcel_ID")

    # ---------------------------------------------------------------------
    # STEP 3: Pure Multi-Family Building Overlay
    # ---------------------------------------------------------------------
    print("Overlaying building footprints inside valid parcels...")
    buildings_raw = gpd.read_parquet("../../global_building_atlas/derived/global_building_atlas_ca.parquet")
    if buildings_raw.crs != TARGET_CRS:
        buildings_raw.to_crs(TARGET_CRS, inplace=True)
        
    buildings_raw['geometry'] = buildings_raw.geometry.make_valid()
    
    # Filter out accessory structures/sheds (<80) and giant structures (>4000) directly by size
    buildings = buildings_raw[(buildings_raw.geometry.area >= 80) & (buildings_raw.geometry.area < 8000)].copy()
    del buildings_raw
    gc.collect()

    # =========================================================================
    # Centroid-Based Building to Parcel Mapping
    # =========================================================================
    print("Assigning building polygons to parcels using centroids...")

    # 1. Create a lightweight temporary GeoDataFrame of building centroids
    # (We retain the original 'id' and structural attributes like 'volume' or 'area')
    building_centroids = buildings.copy()
    building_centroids['geometry'] = building_centroids.geometry.centroid

    # 2. Perform point-in-polygon spatial join
    # Using centroids guarantees every building maps to EXACTLY ONE parcel
    building_m = building_centroids.sjoin(
        valid_parcels[['parcel_ID', 'total_unit', 'geometry']], 
        how="inner", 
        predicate="within" # or "intersects" (identical for points)
    )

    # 3. Restore the original building polygon geometries if needed downstream
    building_m['geometry'] = buildings.loc[building_m.index, 'geometry']
    
    # Drop the temporary spatial join index tracker
    building_m.drop(columns=['index_right'], inplace=True, errors='ignore')

    del building_centroids
    gc.collect()


    # ---------------------------------------------------------------------
    # STEP 5: Regression Setup & Prediction (Parcel-Level Direct Engine)
    # ---------------------------------------------------------------------
    print("Constructing feature matrix and executing OLS Regression...")
    if "height" in building_m.columns and "height_m" not in building_m.columns:
        building_m.rename(columns={"height": "height_m"}, inplace=True)

    # 1. Calculate physical footprint metrics per building
    building_m['area_m2'] = building_m.geometry.area
    building_m['vol_m3'] = building_m['area_m2'] * building_m['height_m']

    # 2. Aggregate building features purely to PARCEL LEVEL to prevent duplicate multiplication
    parcel_features = building_m.groupby('parcel_ID').agg(
        total_b_area=('area_m2', 'sum'),
        total_b_vol=('vol_m3', 'sum'),
        max_height=('height_m', 'max'),
        known_zillow_units=('total_unit', 'first') # Inherited from Zillow join
    ).reset_index()

    # 3. Isolate training dataset (parcels with valid, non-zero Zillow point counts)
    # Exclude extreme input noise (> 2,000 units) from training the regression model
    train_mask = parcel_features['known_zillow_units'].notna() & \
                 (parcel_features['known_zillow_units'] > 0) & \
                 (parcel_features['known_zillow_units'] <= 2000)

    train_data = parcel_features[train_mask].copy()

    # 4. Fit OLS Regression model on clean parcel-level features
    regression_formula = 'known_zillow_units ~ total_b_area + total_b_vol + max_height'
    initial_model = smf.ols(regression_formula, data=train_data).fit()

    # Remove residual outliers (2 standard deviations) to refine model slope
    clean_mask = initial_model.resid.abs() <= (2 * initial_model.resid.std())
    final_model = smf.ols(regression_formula, data=train_data[clean_mask]).fit()

    print(f"-> Fitted Model Parameters: {final_model.params.to_dict()}")

    # 5. Predict units directly for ALL parcels
    parcel_features['predicted_units'] = final_model.predict(parcel_features)

    # 🚀 REASONABLE CAP INJECTION:
    # A single multi-family parcel rarely exceeds 1,200 - 1,500 units.
    # We also enforce a physical minimum volume requirement (~100 m3 per unit).
    volumetric_capacity = np.maximum(1, np.floor(parcel_features['total_b_vol'] / 100.0))
    parcel_features['predicted_units'] = np.clip(
        np.round(parcel_features['predicted_units']), 
        a_min=1, 
        a_max=1200 # Cap predictions at 1,200 units per parcel
    )
    # Ensure prediction doesn't exceed physical volume capacity
    parcel_features['predicted_units'] = np.minimum(parcel_features['predicted_units'], volumetric_capacity)

    # 6. Final Household Unit Decision Gate:
    # - If known_zillow_units exists and is valid (and not a crazy sinkhole > 2000) -> Use Zillow!
    # - Otherwise -> Use the capped regression prediction!
    use_zillow = parcel_features['known_zillow_units'].notna() & \
                 (parcel_features['known_zillow_units'] > 0) & \
                 (parcel_features['known_zillow_units'] <= 2000)

    parcel_features['household_units'] = np.where(
        use_zillow,
        parcel_features['known_zillow_units'],
        parcel_features['predicted_units']
    ).astype(int)

    final_parcel_units = parcel_features[['parcel_ID', 'household_units']].copy()

    del building_m, parcel_features, train_data
    gc.collect()

    # ---------------------------------------------------------------------
    # STEP 6: Final Compilation
    # ---------------------------------------------------------------------
    print("Compiling final attributes...")

    # Convert parcel geometries to centroids
    parcels_clean['geometry'] = parcels_clean.geometry.centroid

    # Extract target Zillow metadata variables
    zillow_attributes = [col for col in ['type', 'value', 'GEOID', 'p_ID', 'code'] if col in zillow_multi_raw.columns]
    parcel_to_zillow_lookup = valid_links_combined[['parcel_ID'] + zillow_attributes].drop_duplicates(subset=['parcel_ID'], keep='first')

    # Compile everything back onto the parcel centroids
    final_centroids = parcels_clean.merge(final_parcel_units, on='parcel_ID', how='inner')
    final_centroids = final_centroids.merge(parcel_to_zillow_lookup, on='parcel_ID', how='left')

    if 'type' in final_centroids.columns:
        final_centroids['type'] = final_centroids['type'].fillna('Multi')

    requested_columns = ['type', 'value', 'GEOID', 'p_ID', 'code', 'household_units', 'geometry']
    existing_cols = [c for c in requested_columns if c in final_centroids.columns]
    final_centroids_output = final_centroids[existing_cols].copy()

    print("Saving parcel centroid output file...")
    output_gdf = final_centroids_output.to_crs(ca_boundary.crs)
    output_gdf.to_parquet("../data/final_multi.parquet")
    print(f"Process complete! Max household units in output: {output_gdf['household_units'].max():,}")

if __name__ == "__main__":
    main()

