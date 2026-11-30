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
    MULTIFAMILY_PATH = "../data/final_multi.parquet"  # Your completed Step 7 output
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
    # STEP 2: The Elimination Gate (Substracting Multi-Family & Commercial)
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
    # Map multi_complete geometries back to raw master using a spatial intersection to capture IDs safely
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
    
    # Pull only necessary tracking columns from your tract file
    tracts_clean = ca_tract[['GEOID', 'geometry']].copy()
    
    # Assign official tract IDs to your single-family leftovers
    leftovers = leftovers.sjoin(tracts_clean, how="inner", predicate="intersects")
    leftovers.drop(columns=['index_right'], errors='ignore', inplace=True)

    del tracts_clean, ca_tract
    gc.collect()

    # =========================================================================
    # STEP 4: Memory-Isolated Chunked Property-Level Attribute Fusion & Export
    # =========================================================================
    print("\n--- STEP 4: Fusing Specific Property-Level Zillow Attributes via Chunking ---")

    # 1. Isolate California Single-Family and Condo Zillow point assets
    zillow_ca = gpd.clip(zillow, ca_boundary)
    zillow_sf = zillow_ca[(zillow_ca['type'] == "Single")].copy()
    
    # 2. RAM PROTECTOR: Wipe out exact overlapping coordinate stacks
    zillow_sf = zillow_sf.drop_duplicates(subset=['geometry']).copy()

    # 3. Group datasets by Census Tract upfront to isolate memory loads
    print("Grouping assets into neighborhood processing clusters...")
    leftover_groups = {name: group for name, group in leftovers.groupby('GEOID')}
    zillow_groups = {name: group for name, group in zillow_sf.groupby('GEOID')}

    unique_geoids = set(leftover_groups.keys()).union(set(zillow_groups.keys()))
    print(f"Executing distance-constrained localized joins across {len(unique_geoids):,} Census Tracts...")

    processed_chunks = []
    counter = 0

    for geoid in unique_geoids:
        b_df = leftover_groups.get(geoid, gpd.GeoDataFrame())
        z_df = zillow_groups.get(geoid, gpd.GeoDataFrame())

        # CRITICAL FIX: If either side is empty, we don't want these buildings. Skip them.
        if z_df.empty or b_df.empty:
            continue

        # ---------------------------------------------------------------------
        # TIER 1: Direct Intersection 
        # Catches the home building when the Zillow point falls directly inside it.
        # ---------------------------------------------------------------------
        direct_matches = gpd.sjoin(
            b_df,
            z_df,
            how="inner",
            predicate="intersects"
        )
        
        # Track what was matched in Tier 1 so we don't double-process them
        matched_b_ids = direct_matches['building_index'].unique()
        matched_z_ids = direct_matches['index_right'].unique()

        # ---------------------------------------------------------------------
        # TIER 2: Proximity Snapping (Strictly Capped at 50 Meters)
        # Catches points on sidewalks/driveways but drops anything further out.
        # ---------------------------------------------------------------------
        remaining_b = b_df[~b_df['building_index'].isin(matched_b_ids)].copy()
        remaining_z = z_df[~z_df.index.isin(matched_z_ids)].copy()

        snapped_matches = gpd.GeoDataFrame()
        if not remaining_b.empty and not remaining_z.empty:
            snapped_matches = gpd.sjoin_nearest(
                remaining_b,
                remaining_z,
                how="inner",
                max_distance=50,  # CRITICAL FIX: Tightened from 150m to 50m
                distance_col="distance_to_point"
            )

        # ---------------------------------------------------------------------
        # CONSOLIDATION: Drop Tier 3 Entirely
        # Only combine valid Tier 1 and Tier 2 verified residential matches.
        # ---------------------------------------------------------------------
        if not direct_matches.empty or not snapped_matches.empty:
            chunk_combined = pd.concat([direct_matches, snapped_matches], ignore_index=True)
            chunk_combined = chunk_combined.drop_duplicates(subset=['building_index']).copy()
            processed_chunks.append(chunk_combined)

        counter += 1
        if counter % 500 == 0:
            print(f"-> Processed {counter} / {len(unique_geoids)} neighborhood tract matrices...")



    # 4. Reconstruct the finalized clean dataset
    print("Consolidating processed localized chunks into final dataframe...")
    if not processed_chunks:
        print("CRITICAL: No structural data matrices could be processed.")
        return

    final_single = gpd.GeoDataFrame(pd.concat(processed_chunks, ignore_index=True), crs=TARGET_CRS)

    # 5. Post-Join vector index sanitization
    final_single.drop(columns=['index_right', 'building_index', 'distance_to_point'], inplace=True, errors='ignore')

    # 6. Enforce single-family metric defaults
    final_single['total_unit'] = 1

    # Convert coordinates back to original geographic standards
    output_dataset = final_single.to_crs(ca_boundary.crs)

    print(f"Success! Output dataset contains {len(output_dataset):,} single-family buildings.")

    # Save to storage disk

    output_dataset.to_parquet("../data/final_single.parquet")

    print("\nProcessing Pipeline Successfully Completed!")


    # # 1. Create 150m buffer geometries around the points
    # zillow_buffers = gpd.GeoDataFrame(
    #     zillow_sf_condo.drop(columns=['geometry']), 
    #     geometry=zillow_sf_condo.geometry.buffer(150), 
    #     crs=TARGET_CRS
    # )

    # # 2. Run a standard intersection join (Vastly faster than sjoin_nearest)
    # matched_join = leftovers.sjoin(zillow_buffers, how="left", predicate="intersects")

    # # 3. Deduplicate so a building doesn't multiply if it touches multiple 150m circles
    # final_single_condo = matched_join.drop_duplicates(subset=['building_index']).copy()

    # # 5. Enforce single-family metric defaults
    # final_single_condo['total_unit'] = 1

    # # Convert coordinates back to original geographic standards
    # output_dataset = final_single_condo.to_crs(ca_boundary.crs)

    # print(f"Success! Output dataset contains {len(output_dataset):,} single-family and condo buildings with specific attributes.")

    # # Save to storage disk
    # output_dataset.to_parquet("../data/final_single_condo.parquet")

    # print("\nProcessing Pipeline Successfully Completed!")

    
if __name__ == "__main__":
    main()