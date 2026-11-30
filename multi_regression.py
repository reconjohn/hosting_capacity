import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.formula.api as smf
import gc


parcels_gdf = gpd.read_parquet("../../solar_potential/data/parcels_final.parquet")
parcels_gdf['parcel_ID'] = parcels_gdf.index

zillow_gdf = gpd.read_parquet("../data/zillow.parquet")
buildings_gdf = gpd.read_parquet("../../solar_potential/data/global_building_atlas/building_files/global_building_atlas_ca.parquet").to_crs(epsg=4326)
# read in ca boundary to clip zillow
ca_boundary = gpd.read_file("../data/ca_state_boundary.geojson")
"""
Estimates the number of multi-family units for Zillow records with missing data
using building footprint volume and OLS regression.
"""

# -------------------------------------------------------------------------
# STEP 1: CRS Optimization (California Albers Equal Area Conic)
# -------------------------------------------------------------------------
print("Projecting datasets to EPSG:3310 to ensure precise areas & distances...")
PROJ_CRS = "EPSG:3310"

if ca_boundary.crs != PROJ_CRS: ca_boundary = ca_boundary.to_crs(PROJ_CRS)

parcels = parcels_gdf[['parcel_ID', 'geometry']].to_crs(PROJ_CRS)
buildings = buildings_gdf.to_crs(PROJ_CRS)

# Isolate multi-family raw records from Zillow
zillow_multi_raw = zillow_gdf[
    (zillow_gdf['type'] == "Multi") & (zillow_gdf['code'] != "RR106")
].copy().to_crs(PROJ_CRS)

# Fix potential topology issues immediately after reprojection
parcels['geometry'] = parcels['geometry'].buffer(0)
buildings['geometry'] = buildings['geometry'].buffer(0)

# Track original unique indices to prevent data loss or leakage
zillow_multi_raw['zillow_index'] = zillow_multi_raw.index

# -------------------------------------------------------------------------
# STEP 2: Unified Spatial Joins (Inside Parcels + Near Parcels within 70m)
# -------------------------------------------------------------------------
print("Spatially joining Zillow points to parcel boundaries (inside & within 70m)...")

# 1. Capture points strictly inside parcel boundaries
inside_join = parcels.sjoin(zillow_multi_raw, predicate="contains")
matched_zillow_indices = inside_join['zillow_index'].unique()

# 2. Isolate orphan points sitting outside boundaries
orphans = zillow_multi_raw[~zillow_multi_raw['zillow_index'].isin(matched_zillow_indices)].copy()

if not orphans.empty:
    # Snap orphan points to the nearest parcel boundary within a 70-meter threshold
    near_join = gpd.sjoin_nearest(
        parcels,
        orphans,
        how="inner",
        max_distance=70,
        distance_col="dist_to_parcel"
    )
    # Deduplicate: if an orphan is close to 2 parcels, assign to the single closest one
    near_join = near_join.sort_values("dist_to_parcel").drop_duplicates(subset=['zillow_index'], keep='first')
    near_join = near_join.drop(columns=['dist_to_parcel'])
    
    # Combine inside matches and near-boundary snapped matches into a unified frame
    unified_join = pd.concat([inside_join, near_join], ignore_index=True)
else:
    unified_join = inside_join
    
# Aggregate total known units per parcel across both inside and snapped points
units_sum = unified_join.groupby('parcel_ID')['unit'].sum()

# Create clean valid_parcels lookup dataset
valid_parcels = unified_join.drop(columns=['unit', 'index_right'], errors='ignore')
valid_parcels = valid_parcels.drop_duplicates(subset='parcel_ID', keep='first')
valid_parcels = valid_parcels.set_index('parcel_ID').join(units_sum).reset_index()
valid_parcels.rename(columns={"unit": "total_unit"}, inplace=True)

# =========================================================================
# STEP 3: Optimized Building-Parcel Overlay & Selective Rescue
# =========================================================================
print("Filtering and resolving building footprints within valid parcels...")

# 1. Spatially cross-join buildings to parcels
building_matches = buildings.sjoin(valid_parcels, how="inner", predicate="intersects")
building_matches = building_matches.drop(columns=['index_right'], errors='ignore')

# 2. Compute intersection areas
parcel_geoms = valid_parcels[['parcel_ID', 'geometry']].rename(columns={'geometry': 'parcel_geometry'})
building_matches = building_matches.merge(parcel_geoms, on='parcel_ID', how='left')

right_geoseries = gpd.GeoSeries(building_matches['parcel_geometry'], index=building_matches.index, crs=buildings.crs)
building_matches["intersection_area"] = building_matches.geometry.intersection(right_geoseries).area
del right_geoseries, parcel_geoms  # Clear memory instantly

# 3. Deduplicate straddling structures
building_with_parcels = (
    building_matches
    .sort_values("intersection_area", ascending=False)
    .drop_duplicates(subset=["id"], keep="first")
    .drop(columns=["intersection_area"])
)
del building_matches  # Drop huge temporary dataframe

# 4. RESCUE THE OBISPO BUILDINGS (Filtered to realistic multi-family footprint sizes to save RAM)
# Only rescue buildings with an area > 80 m2 (~860 sq ft) to filter out millions of tiny sheds causing your RAM crash
large_buildings = buildings[buildings.geometry.area > 80]
orphan_buildings = large_buildings[~large_buildings['id'].isin(building_with_parcels['id'])].copy()

orphan_buildings['parcel_ID'] = 'GAP_' + orphan_buildings['id'].astype(str)
orphan_buildings['total_unit'] = np.nan 

# 5. Combine and free memory
building_m = pd.concat([building_with_parcels, orphan_buildings], ignore_index=True)
del building_with_parcels, orphan_buildings, large_buildings
gc.collect()  # Force windows/linux to reclaim dropped memory cache immediately

# =========================================================================
# STEP 4: Physical Feature Matrix Construction
# =========================================================================
if "height" in building_m.columns and "height_m" not in building_m.columns:
    building_m.rename(columns={"height": "height_m"}, inplace=True)
    
building_m['area_m2'] = building_m.geometry.area
building_m['height_times_area'] = building_m['height_m'] * building_m['area_m2']

# =========================================================================
# STEP 5 & 6: In-Place Slicing and Predictions (No More Dataframe Copying!)
# =========================================================================

# Instead of using .copy(), use views and direct assignment to stop duplicating blocks
building_w_units = building_m[building_m['total_unit'].notna() & (building_m['total_unit'] > 0)]

total_area_parcel = building_w_units.groupby('parcel_ID')['area_m2'].sum(min_count=1)
sum_ha_parcel = building_w_units.groupby('parcel_ID')['height_times_area'].sum()

# Map metrics straight to building_m to keep RAM continuous
building_m = building_m.join(total_area_parcel.rename('total_area_m2'), on='parcel_ID')
building_m = building_m.join(sum_ha_parcel.rename('sum_height_area'), on='parcel_ID')

building_m['weighted_height_m'] = (building_m['sum_height_area'] / building_m['total_area_m2']).fillna(building_m['height_m'])
building_m['total_area_m2'] = building_m['total_area_m2'].fillna(building_m['area_m2'])

# Drop heavy aggregated sum helper columns to clear space
building_m.drop(columns=['sum_height_area'], inplace=True, errors='ignore')
del total_area_parcel, sum_ha_parcel
gc.collect()

# Create a highly compact dataframe strictly for the OLS modeling arrays
model_data = building_m[building_m['total_unit'].notna() & (building_m['total_unit'] > 0)].drop_duplicates(subset=['parcel_ID'], keep='first')

regression_formula = 'total_unit ~ total_area_m2 + weighted_height_m'
initial_model = smf.ols(regression_formula, data=model_data).fit()
residuals = initial_model.resid
clean_mask = residuals.abs() <= (2 * residuals.std())

# Fit final math model on clean parcel masks
building_units_clean_parcels = model_data[clean_mask]['parcel_ID'].unique()
final_model = smf.ols(regression_formula, data=model_data[model_data['parcel_ID'].isin(building_units_clean_parcels)]).fit()

intercept = final_model.params.iloc[0]
slope_area = final_model.params.get('total_area_m2')
slope_height = final_model.params.get('weighted_height_m')
del model_data, residuals
gc.collect()

# --- PREDICTION FLOW (In-Place Masks) ---
print("Evaluating missing parameters and distributing values across rows...")

# Find indices of rows that require estimation (missing or out of bounds)
missing_mask = building_m['total_unit'].isna() | (building_m['total_unit'] == 0) | (~building_m['parcel_ID'].isin(building_units_clean_parcels))

# Calculate share and execute matrix calculations directly on targeted elements without slicing off arrays
area_share = building_m.loc[missing_mask, 'area_m2'] / building_m.loc[missing_mask, 'total_area_m2'].replace(0, np.nan)
area_share = area_share.fillna(1.0)

parcel_total_pred = intercept + (building_m.loc[missing_mask, 'total_area_m2'] * slope_area) + (building_m.loc[missing_mask, 'weighted_height_m'] * slope_height)

# Assign directly back to main matrix
building_m.loc[missing_mask, 'total_unit'] = np.round(parcel_total_pred * area_share).clip(lower=1)

# Drop secondary training variables before final saving pass
building_m.drop(columns=['height_times_area', 'total_area_m2', 'weighted_height_m'], inplace=True, errors='ignore')
gc.collect()







# =========================================================================
# STEP 3: Building-Parcel Overlay & Straddle Deduplication (Fixed Baseline)
# =========================================================================
print("Filtering and resolving building footprints within valid parcels...")

# 1. Spatially cross-join buildings to parcels using an intersection predicate
building_matches = buildings.sjoin(valid_parcels, how="inner", predicate="intersects")
building_matches = building_matches.drop(columns=['index_right'], errors='ignore')

# 2. Safely merge parcel geometries into the dataframe under a distinct name to map intersections
parcel_geoms = valid_parcels[['parcel_ID', 'geometry']].rename(columns={'geometry': 'parcel_geometry'})
building_matches = building_matches.merge(parcel_geoms, on='parcel_ID', how='left')

# 3. Calculate intersection area by converting the right-side vector to a matching GeoSeries
# (Specifying the left side's index keeps GeoPandas completely happy and suppresses index errors)
right_geoseries = gpd.GeoSeries(building_matches['parcel_geometry'], index=building_matches.index, crs=buildings.crs)
building_matches["intersection_area"] = building_matches.geometry.intersection(right_geoseries).area

# 4. Clean up the temporary column used for geometry math
building_matches = building_matches.drop(columns=['parcel_geometry'])

# 5. Deduplicate straddling structures based on maximum overlapping area
building_with_parcels = (
    building_matches
    .sort_values("intersection_area", ascending=False)
    .drop_duplicates(subset=["id"], keep="first")
    .drop(columns=["intersection_area"])
)

# 6. RESCUE THE OBISPO BUILDINGS: Catch buildings that do not touch any parcel
orphan_buildings = buildings[~buildings['id'].isin(building_with_parcels['id'])].copy()

# Inject fallback metrics so they process smoothly through downstream groupby steps
orphan_buildings['parcel_ID'] = 'GAP_' + orphan_buildings['id'].astype(str)
orphan_buildings['total_unit'] = np.nan 

# 7. Combine everything cleanly into the primary working dataframe
building_m = pd.concat([building_with_parcels, orphan_buildings], ignore_index=True)
print(f"Success! Managed {len(building_m):,} structures. Data-gap features isolated successfully.")


# -------------------------------------------------------------------------
# STEP 4: Physical Feature Matrix Construction
# -------------------------------------------------------------------------
print("Calculating physical metrics for building footprints...")
if "height" in building_m.columns and "height_m" not in building_m.columns:
    building_m.rename(columns={"height": "height_m"}, inplace=True)
    
building_m['area_m2'] = building_m.geometry.area
building_m['height_times_area'] = building_m['height_m'] * building_m['area_m2']

# -------------------------------------------------------------------------
# STEP 5: Regression Model Setup (~ Area + Weighted Height)
# -------------------------------------------------------------------------
print("Training OLS regression model on known records...")
# Isolate training set with valid known unit structures
building_w_units = building_m[
    building_m['total_unit'].notna() & (building_m['total_unit'] > 0)
].copy()

# Aggregate training features at the parcel level: Sum of Area, Sum of (Height * Area)
total_area_parcel = building_w_units.groupby('parcel_ID')['area_m2'].sum(min_count=1)
sum_ha_parcel = building_w_units.groupby('parcel_ID')['height_times_area'].sum()

building_w_units = building_w_units.join(total_area_parcel.rename('total_area_m2'), on='parcel_ID')
building_w_units = building_w_units.join(sum_ha_parcel.rename('sum_height_area'), on='parcel_ID')

# Compute the Area-Weighted Average Height for the parcel
building_w_units['weighted_height_m'] = building_w_units['sum_height_area'] / building_w_units['total_area_m2']
building_w_units['weighted_height_m'] = building_w_units['weighted_height_m'].fillna(building_w_units['height_m'])
building_w_units['total_area_m2'] = building_w_units['total_area_m2'].fillna(building_w_units['area_m2'])

# Deduplicate by parcel to isolate clean modeling samples
model_data = building_w_units.drop_duplicates(subset=['parcel_ID'], keep='first')

regression_formula = 'total_unit ~ total_area_m2 + weighted_height_m'

# Initial regression pass to catch structural anomalies
initial_model = smf.ols(regression_formula, data=model_data).fit()
residuals = initial_model.resid
clean_mask = residuals.abs() <= (2 * residuals.std())

building_units_clean = model_data[clean_mask].copy()
building_outliers = model_data[~clean_mask].copy()

# Train finalized regression model on cleaned data
final_model = smf.ols(regression_formula, data=building_units_clean).fit()
intercept = final_model.params.iloc[0]
slope_area = final_model.params.get('total_area_m2')
slope_height = final_model.params.get('weighted_height_m')

# -------------------------------------------------------------------------
# STEP 6: Predict Missing Values and Distribute Units
# -------------------------------------------------------------------------
print("Predicting and distributing missing multi-family units...")
# Isolate records requiring unit allocation
missing_units = building_m[building_m['total_unit'].isna() | (building_m['total_unit'] == 0)].copy()

# Aggregate features by parcel ID using identical training column names
missing_area_parcel = missing_units.groupby('parcel_ID')['area_m2'].sum(min_count=1)
missing_ha_parcel = missing_units.groupby('parcel_ID')['height_times_area'].sum()

missing_units = missing_units.join(missing_area_parcel.rename('total_area_m2'), on='parcel_ID')
missing_units = missing_units.join(missing_ha_parcel.rename('sum_height_area'), on='parcel_ID')

# Compute Area-Weighted Height for missing sample parcels
missing_units['weighted_height_m'] = missing_units['sum_height_area'] / missing_units['total_area_m2']
missing_units['weighted_height_m'] = missing_units['weighted_height_m'].fillna(missing_units['height_m'])
missing_units['total_area_m2'] = missing_units['total_area_m2'].fillna(missing_units['area_m2'])

# Combine missing structures with statistical outliers for prediction evaluation
to_predict = pd.concat([building_outliers, missing_units], ignore_index=True)

# Calculate a building's physical footprint share relative to its host parcel
to_predict['area_share'] = to_predict['area_m2'] / to_predict['total_area_m2'].replace(0, np.nan)
to_predict['area_share'] = to_predict['area_share'].fillna(1.0)

# Evaluate prediction logic: Estimate parcel unit counts using both slopes
parcel_total_pred = intercept + (to_predict['total_area_m2'] * slope_area) + (to_predict['weighted_height_m'] * slope_height)

# Distribute the estimated units proportionally based on footprint area share
to_predict['total_unit'] = np.round(parcel_total_pred * to_predict['area_share'])
to_predict['total_unit'] = to_predict['total_unit'].clip(lower=1) # Enforce a minimum of 1 unit per structure

# Clean up metric temporary naming constraints prior to merging shapes
to_predict = to_predict.drop(columns=['sum_height_area', 'area_share', 'residual'], errors='ignore')
building_units_clean = building_units_clean.drop(columns=['sum_height_area'], errors='ignore')

# -------------------------------------------------------------------------
# STEP 7: Final Dataset Compilation
# -------------------------------------------------------------------------
multi_complete = pd.concat([building_units_clean, to_predict], ignore_index=True)
multi_complete = multi_complete.drop(columns=['height_times_area'], errors='ignore')
multi_complete = multi_complete.to_crs(zillow_gdf.crs) # Revert to initial coordinate projection layout

print(f"Process complete! Output dataset contains {len(multi_complete):,} estimated observations.")

multi_complete.to_parquet("../data/final_multi.parquet")


