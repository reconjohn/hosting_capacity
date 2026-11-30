import os
import gc
import pandas as pd
import numpy as np
import geopandas as gpd

def main():
    # =========================================================================
    # STEP 1: Environment Setup & Data Loading
    # =========================================================================
    print("--- STEP 1: Initializing High-Efficiency Regression Pipeline ---")
    TARGET_CRS = "EPSG:3310"  # California Albers Equal Area Conic

    PARCELS_PATH = "../../parcel_process/derived/parcels_clean.parquet"
    MASTER_BUILDINGS_PATH = "../../global_building_atlas/derived/global_building_atlas_ca.parquet"
    ZILLOW_PATH = "../../Feeder/data/zillow.parquet"
    BOUNDARY_PATH = "../data/ca_state_boundary.geojson"

    print("Loading datasets...")
    parcels_raw = gpd.read_parquet(PARCELS_PATH)
    buildings_raw = gpd.read_parquet(MASTER_BUILDINGS_PATH)
    zillow_raw = gpd.read_parquet(ZILLOW_PATH)
    ca_boundary = gpd.read_file(BOUNDARY_PATH)

    # Standardize projections upfront
    print("Standardizing coordinate reference systems to EPSG:3310 upfront...")
    for gdf in [parcels_raw, buildings_raw, zillow_raw, ca_boundary]:
        if gdf.crs != TARGET_CRS:
            gdf.to_crs(TARGET_CRS, inplace=True)

    # Topological Cleaning
    print("Executing high-speed topological repair via native .make_valid()...")
    parcels_raw['geometry'] = parcels_raw.geometry.make_valid()
    buildings_raw['geometry'] = buildings_raw.geometry.make_valid()
    
    # Create unique text indices for fast tracking
    parcels_raw['parcel_index'] = parcels_raw.index.astype(str)

    # =========================================================================
    # STEP 1.5: Filter Non-Residential Building Footprints by Area Upfront
    # =========================================================================
    print("\n--- STEP 1.5: Filtering Out Non-Residential Footprints By Area Upfront ---")
    buildings_raw['area_m2'] = buildings_raw.geometry.area
    
    # Remove small sheds/outbuildings (<70m2) and massive commercial structures (>20,000m2)
    buildings_filtered = buildings_raw[
        (buildings_raw['area_m2'] >= 70) & (buildings_raw['area_m2'] <= 20000)
    ].copy()
    
    print(f"-> Buildings: Reduced from {len(buildings_raw):,} to {len(buildings_filtered):,} footprints.")
    del buildings_raw
    gc.collect()

    # =========================================================================
    # STEP 2: Filter Zillow Data & Conditional Deduplication
    # =========================================================================
    print("\n--- STEP 2: Filtering and Smart Deduplication of Zillow Points ---")
    
    # Isolate single family and condo cohorts separately
    z_deduped = zillow_raw[(zillow_raw['type'] == 'Single') | (zillow_raw['code'] == 'RR106')].copy()
    
    del zillow_raw
    gc.collect()

    # =========================================================================
    # STEP 3: Upfront Global Spatial Join (Zillow Points -> Parcels)
    # =========================================================================
    print("\n--- STEP 3: Mapping Zillow Points to Parcel Geometries Globally ---")
    
    # Join points to parcels. 'inner' drops non-residential parcels lacking Zillow data.
    z_with_parcels = gpd.sjoin(
        z_deduped, 
        parcels_raw[['parcel_index', 'geometry']], 
        how="inner", 
        predicate="within"
    )
    del z_deduped
    gc.collect()

    if z_with_parcels.empty:
        print("CRITICAL: Spatial join yielded 0 matches between Zillow points and Parcels.")
        return

    # =========================================================================
    # STEP 3.5: Calculate Total Building Volume per Parcel
    # =========================================================================
    print("\n--- STEP 3.5: Calculating Building Volumes per Parcel ---")
    

    # Determine height column name dynamically
    HEIGHT_COL = 'height' if 'height' in buildings_filtered.columns else 'elevation'
    if HEIGHT_COL not in buildings_filtered.columns:
        buildings_filtered[HEIGHT_COL] = 3.5  # Fallback to standard single-story height (3.5m)
        
    # Volume = Area * Height
    buildings_filtered['b_volume'] = buildings_filtered['area_m2'] * buildings_filtered[HEIGHT_COL]

    # 1. Create a copy of building data with point geometries representing centroids
    buildings_centroids = buildings_filtered[['b_volume', 'geometry']].copy()
    buildings_centroids['geometry'] = buildings_centroids.geometry.centroid

    # 2. Perform spatial join mapping centroids to parcel polygons
    # 'intersects' or 'within' works identically for point-in-polygon joins
    b_to_parcel = gpd.sjoin(
        buildings_centroids, 
        parcels_raw[['parcel_index', 'geometry']], 
        how="inner", 
        predicate="within"
    )

    # 3. Aggregate building metrics per parcel
    building_metrics = b_to_parcel.groupby('parcel_index').agg(
        building_polygon_count=('b_volume', 'count'),
        total_building_volume=('b_volume', 'sum')
    ).reset_index()

    del buildings_centroids, b_to_parcel
    gc.collect()


    # =========================================================================
    # STEP 4: Tabular Grouping & Statistical Oulier Correction (Linear Regression)
    # =========================================================================
    print("\n--- STEP 4: Grouping Units and Executing Regression Outlier Filtering ---")
    
    zillow_cols = ['type', 'value', 'GEOID', 'code', 'area', 'p_ID']
    agg_schema = {col: 'first' for col in zillow_cols if col in z_with_parcels.columns}
    agg_schema['index_right'] = 'count'

    # Fast tabular grouping to establish initial household unit counts
    parcel_counts = z_with_parcels.groupby('parcel_index').agg(agg_schema).reset_index()
    parcel_counts.rename(columns={'index_right': 'zillow_point_count'}, inplace=True)


    # --- 🔄 YOUR MERGE BLOCK 🔄 ---
    # Merge our structural building counts and volume data into the Zillow aggregation dataframe
    merged_metrics = parcel_counts.merge(building_metrics, on='parcel_index', how='left')
    merged_metrics['building_polygon_count'] = merged_metrics['building_polygon_count'].fillna(0).astype(int)
    merged_metrics['total_building_volume'] = merged_metrics['total_building_volume'].fillna(0)
    del parcel_counts, building_metrics
    gc.collect()

    # =========================================================================
    # SMART FLOOR RULE INJECTION (Handles Aggregated Roof Polygons)
    # =========================================================================
    # Identify condo units based on classification code
    is_condo = merged_metrics['code'] == 'RR106'

    # Baseline for Single Family: Take whichever is higher between points and distinct building count
    sf_floor = np.maximum(
        merged_metrics['zillow_point_count'], 
        merged_metrics['building_polygon_count']
    )

    # CONDITIONAL RULE:
    # 1. If Condo / Aggregated footprint -> Keep zillow_point_count untouched (trust stacked/grouped points)
    # 2. If Single Family -> Apply the sf_floor baseline (ensure multiple house polygons are accounted for)
    merged_metrics['household_units'] = np.where(
        is_condo,
        merged_metrics['zillow_point_count'],  # Trust condo points on merged polygons
        sf_floor                                # Protect single family detached houses
    )

# --- 🚀 LEVERAGE-CLEANED REGRESSION ENGINE 🚀 ---
    X = merged_metrics['total_building_volume'].values
    y = merged_metrics['household_units'].values

    # 1. Create a training mask that filters out extreme spatial sinkholes 
    # (e.g., exclude properties claiming > 50 units BEFORE fitting the line)
    train_mask = (y <= 300) & (X > 0)

    # 2. Fit the linear trend line ONLY on sensible, non-sinkhole properties
    slope, intercept = np.polyfit(X[train_mask], y[train_mask], deg=1)
    
    # Calculate predicted household values based on the physical volume curve
    merged_metrics['predicted_units'] = np.maximum(1, np.round(slope * X + intercept)).astype(int)
    
    # Calculate the model residuals (discrepancy between reported points and predicted capacity)
    merged_metrics['residual'] = y - (slope * X + intercept)

    merged_metrics.sort_values(by='residual')

    # =========================================================================
    # REVISED OUTLIER REPLACEMENT (Targeted Physical Logic Gate)
    # =========================================================================
    
    # 1. Identify Single-Family sinkholes (e.g., > 10 units AND exceeds prediction)
    is_sf = merged_metrics['type'] == 'Single'
    sf_sinkhole = is_sf & (merged_metrics['household_units'] > 10) & (merged_metrics['household_units'] > merged_metrics['predicted_units'])

    # 2. Identify Zero/Tiny Building Sinkholes (e.g., < 200m3 volume but > 5 households claimed)
    no_building_sinkhole = (merged_metrics['total_building_volume'] < 200.0) & (merged_metrics['household_units'] > 5)

    # 3. Combine sinkhole masks (ONLY target positive crazy over-counts)
    sinkhole_mask = sf_sinkhole | no_building_sinkhole

    print(f"-> Identified and cleaned {sinkhole_mask.sum():,} coordinate sinkhole parcels.")

    # 🚀 REPLACEMENT: Replace ONLY the confirmed sinkhole over-counts with predicted_units
    merged_metrics.loc[sinkhole_mask, 'household_units'] = merged_metrics.loc[sinkhole_mask, 'predicted_units']

    # Clean up intermediate regression columns
    merged_metrics.drop(columns=['predicted_units', 'residual'], inplace=True, errors='ignore')
    
    # Rename 'merged_metrics' to 'parcel_counts' so it maps seamlessly into your existing Step 5 block
    parcel_counts = merged_metrics.copy()
    
    # Drop mathematical intermediate evaluation tracks before moving to merge step
    # parcel_counts.drop(columns=['zillow_point_count', 'building_polygon_count', 'total_building_volume', 'predicted_units', 'residual'], inplace=True, errors='ignore')
    
    parcel_counts.drop(columns=['zillow_point_count', 'building_polygon_count', 'total_building_volume'], inplace=True, errors='ignore')
    
    del z_with_parcels, merged_metrics
    gc.collect()


    # =========================================================================
    # STEP 5: Merge Counts Back to Parcel Geometries & Convert to Centroids
    # =========================================================================
    print("\n--- STEP 5: Merging Data and Converting Parcels to Centroids ---")
    
    # Calculate geometric area of parcel polygons right before converting to centroid points
    parcels_raw['area'] = parcels_raw.geometry.area
    
    # Merge the tabular validated counts back to the complete parcel dataframe geometries
    final_parcels = parcels_raw.merge(parcel_counts, on='parcel_index', how='inner')
    del parcels_raw, parcel_counts
    gc.collect()

    # Convert the clean residential parcel polygons into their centroid point representations
    final_parcels['geometry'] = final_parcels.geometry.centroid
    final_parcels.drop(columns=['parcel_index'], inplace=True, errors='ignore')

    # Explicitly filter down to ONLY your requested columns (plus geometry)
    requested_columns = ['type', 'value', 'GEOID', 'p_ID', 'area', 'code', 'household_units', 'geometry']
    
    # Ensure we only slice columns that actually exist to avoid KeyErrors
    existing_columns = [col for col in requested_columns if col in final_parcels.columns]
    final_output = final_parcels[existing_columns].copy()
    
    del final_parcels
    gc.collect()

    # =========================================================================
    # STEP 6: Output Export
    # =========================================================================
    print("Re-projecting output to state boundary geographic standards...")
    output_dataset = final_output.to_crs(ca_boundary.crs)
    del final_output, ca_boundary
    gc.collect()

    output_path = "../data/final_joined_properties.parquet"
    output_dataset.to_parquet(output_path)
    print(f"\nPipeline Successful! Statistical regression cleanup generated {len(output_dataset):,} validated assets.")

if __name__ == "__main__":
    main()