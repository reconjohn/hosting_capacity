import os
import gc
import pandas as pd
import numpy as np
import geopandas as gpd

def main():
    # =========================================================================
    # STEP 1: Environment Setup & Data Loading
    # =========================================================================
    print("--- STEP 1: Initializing Elimination Pipeline ---")
    TARGET_CRS = "EPSG:3310"  # California Albers Equal Area Conic

    # File Paths
    MULTIFAMILY_PATH = "../data/final_multi.parquet"  
    MASTER_BUILDINGS_PATH = "../../solar_potential/data/global_building_atlas/building_files/global_building_atlas_ca.parquet"
    ZILLOW_PATH = "../data/zillow.parquet"
    TRACTS_PATH = "../derived/ca_geoid.gpkg"
    BOUNDARY_PATH = "../data/ca_state_boundary.geojson"

    print("Loading datasets...")
    multi_complete = gpd.read_parquet(MULTIFAMILY_PATH)
    buildings_raw = gpd.read_parquet(MASTER_BUILDINGS_PATH)
    zillow = gpd.read_parquet(ZILLOW_PATH)
    ca_tract = gpd.read_file(TRACTS_PATH)
    ca_boundary = gpd.read_file(BOUNDARY_PATH)

    # Standardize Projections to California Albers upfront
    print("Standardizing coordinate reference systems to EPSG:3310...")
    if multi_complete.crs != TARGET_CRS: multi_complete = multi_complete.to_crs(TARGET_CRS)
    if buildings_raw.crs != TARGET_CRS: buildings_raw = buildings_raw.to_crs(TARGET_CRS)
    if zillow.crs != TARGET_CRS: zillow = zillow.to_crs(TARGET_CRS)
    if ca_tract.crs != TARGET_CRS: ca_tract = ca_tract.to_crs(TARGET_CRS)
    if ca_boundary.crs != TARGET_CRS: ca_boundary = ca_boundary.to_crs(TARGET_CRS)

    # Clean geometry fragments
    buildings_raw['geometry'] = buildings_raw.geometry.buffer(0)
    ca_tract['geometry'] = ca_tract.geometry.buffer(0)

    # Ensure unique tracking indexes on the raw master buildings
    buildings_raw['building_index'] = buildings_raw.index.astype(str)

    # =========================================================================
    # STEP 2: The Elimination Gate (Subtracting Multi-Family & Commercial)
    # =========================================================================
    print("\n--- STEP 2: Executing Process of Elimination ---")
    total_raw_count = len(buildings_raw)

    # Rule A: Remove buildings larger than 400 square meters
    print("Filtering out structural shapes >= 400 m2 (Commercial/Industrial/Macro)...")
    buildings_raw['area_m2'] = buildings_raw.geometry.area
    leftovers = buildings_raw[buildings_raw['area_m2'] < 400].copy()
    print(f"-> Removed {total_raw_count - len(leftovers):,} large commercial/industrial shapes.")

    # Rule B: Remove buildings that were already matched in multi_complete
    print("Identifying and evicting previously matched Multi-Family footprints...")
    matched_multi_spatial = leftovers.sjoin(multi_complete[['geometry']], how="inner", predicate="intersects")
    multi_building_ids = matched_multi_spatial['building_index'].unique()
    
    # Run the subtraction
    leftovers = leftovers[~leftovers['building_index'].isin(multi_building_ids)].copy()
    print(f"-> Subtracted {len(multi_building_ids):,} verified Multi-Family structures.")
    print(f"-> Remaining 'Leftovers' (Single Family): {len(leftovers):,}")

    del matched_multi_spatial, multi_building_ids, multi_complete, buildings_raw
    gc.collect()

    # =========================================================================
    # STEP 3: Clean Spatial Anchoring to Tract Grids
    # =========================================================================
    print("\n--- STEP 3: Anchoring Leftover Structures into Census Tract Mappings ---")
    
    tracts_clean = ca_tract[['GEOID', 'geometry']].copy()
    leftovers = leftovers.sjoin(tracts_clean, how="inner", predicate="intersects")
    leftovers.drop(columns=['index_right'], errors='ignore', inplace=True)

    del tracts_clean, ca_tract
    gc.collect()

    # =========================================================================
    # STEP 4: 1-to-1 Attribute Fusion Without Replacement & Export
    # =========================================================================
    print("\n--- STEP 4: Fusing Zillow Attributes via 1-to-1 Spatial Assignment Loop ---")

    # 1. Isolate California Single-Family Zillow point assets
    zillow_ca = gpd.clip(zillow, ca_boundary)
    zillow_sf = zillow_ca[(zillow_ca['type'] == "Single")].copy()
    
    # CRITICAL FIX: Do NOT drop duplicates by geometry. We need all stacked records!
    zillow_sf = zillow_sf.drop_duplicates().copy() 

    # 2. Group datasets by Census Tract upfront to isolate memory loads
    print("Grouping assets into neighborhood processing clusters...")
    leftover_groups = {name: group for name, group in leftovers.groupby('GEOID')}
    zillow_groups = {name: group for name, group in zillow_sf.groupby('GEOID')}

    unique_geoids = set(leftover_groups.keys()).union(set(zillow_groups.keys()))
    print(f"Executing 1-to-1 iterative allocation across {len(unique_geoids):,} Census Tracts...")

    processed_chunks = []
    counter = 0

    for geoid in unique_geoids:
        b_df = leftover_groups.get(geoid, gpd.GeoDataFrame())
        z_df = zillow_groups.get(geoid, gpd.GeoDataFrame())

        if z_df.empty or b_df.empty:
            continue

        # ---------------------------------------------------------------------
        # TIER 1: Direct Intersection
        # ---------------------------------------------------------------------
        direct_matches = gpd.sjoin(
            b_df,
            z_df,
            how="inner",
            predicate="intersects"
        )
        
        # Track matches to isolate the remaining pool
        matched_b_ids = direct_matches['building_index'].unique()
        matched_z_ids = direct_matches['index_right'].unique()

        remaining_b = b_df[~b_df['building_index'].isin(matched_b_ids)].copy()
        remaining_z = z_df[~z_df.index.isin(matched_z_ids)].copy()

        # ---------------------------------------------------------------------
        # TIER 2: Iterative 1-to-1 Snapping Without Replacement
        # Resolves stacked point anomalies across parcels/subdivisions
        # ---------------------------------------------------------------------
        snapped_records = []
        
        if not remaining_b.empty and not remaining_z.empty:
            # Keep a mutable tracking copy of available building footprints
            available_buildings = remaining_b.copy()
            
            for _, z_row in remaining_z.iterrows():
                if available_buildings.empty:
                    break  # Out of buildings in this tract
                
                # Vectorized distance calculation from the current point to all remaining roofs
                distances = available_buildings.geometry.distance(z_row.geometry)
                nearest_idx = distances.idxmin()
                min_dist = distances.loc[nearest_idx]
                
                # Safe upper distance ceiling to span a large parcel/subdivision (300 meters)
                if min_dist <= 300:
                    # Isolate the matched footprint and assign the Zillow data payload
                    matched_house = available_buildings.loc[[nearest_idx]].copy()
                    for col in remaining_z.columns:
                        if col != 'geometry':
                            matched_house[col] = z_row[col]
                    
                    snapped_records.append(matched_house)
                    
                    # WITHOUT REPLACEMENT: Evict this building footprint from the available pool
                    available_buildings = available_buildings.drop(nearest_idx)

        # ---------------------------------------------------------------------
        # CONSOLIDATION
        # ---------------------------------------------------------------------
        tier2_matches = gpd.GeoDataFrame()
        if snapped_records:
            tier2_matches = gpd.GeoDataFrame(pd.concat(snapped_records, ignore_index=True), crs=TARGET_CRS)

        if not direct_matches.empty or not tier2_matches.empty:
            chunk_combined = pd.concat([direct_matches, tier2_matches], ignore_index=True)
            chunk_combined = chunk_combined.drop_duplicates(subset=['building_index']).copy()
            processed_chunks.append(chunk_combined)

        counter += 1
        if counter % 500 == 0:
            print(f"-> Processed {counter} / {len(unique_geoids)} neighborhood tract matrices...")

    # 4. Reconstruct the finalized clean dataset
    print("Consolidating processed localized chunks into final dataframe...")
    if not processed_chunks:
        print("CRITICAL: No structural data matrices matched the allocation thresholds.")
        return

    final_single = gpd.GeoDataFrame(pd.concat(processed_chunks, ignore_index=True), crs=TARGET_CRS)

    # 5. Post-Join vector index sanitization
    final_single.drop(columns=['index_right', 'building_index'], inplace=True, errors='ignore')

    # 6. Enforce single-family metric defaults
    final_single['total_unit'] = 1

    # Convert coordinates back to original geographic standards
    output_dataset = final_single.to_crs(ca_boundary.crs)

    print(f"Success! Output dataset contains {len(output_dataset):,} single-family buildings.")

    # Save to storage disk
    output_dataset.to_parquet("../data/final_single.parquet")
    print("\nProcessing Pipeline Successfully Completed!")

if __name__ == "__main__":
    main()