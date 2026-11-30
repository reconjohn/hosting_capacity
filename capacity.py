import os
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.strtree import STRtree
from shapely.prepared import prep

def main():

    TARGET_CRS = "EPSG:3310"

    PARCEL_SINGLE = "../data/final_joined_properties.parquet"
    PARCEL_MULTI  = "../data/final_multi.parquet"

    FEEDER_DIR = "../data/IOU_data"

    TERRITORY_FILE = "../../Feeder/data/Service_Territory/California_Electric_Utility_Service_Territory.shp"

    UTILITIES = ["pge", "sce", "sdge"]

    COLUMN_MAP = {
        "pge": {
            "LoadCapacity_kW": "load_capacity",
            "GenericCapacity_no_OpFlex_kW": "pv_capacity",
            "GenericPVCapacity_kW": "pv_capacity_opflex",
            "FeederId": "feeder_id", # 182671110
            "Division": "division", # Los Padres, not substation
        },
        "sce": {
            "ica_overall_load": "load_capacity",
            "ica_overall_pv": "pv_capacity",
            "ica_overall_pv_op_flex": "pv_capacity_opflex",
            "circuit_name": "feeder_id", # Wasp
            "substation_name": "division", # Vegas, substation
        },
        "sdge": {
            "ICAWOF_UNILOAD": "load_capacity",
            "ICAWNOF_PVGENERATION": "pv_capacity",
            "ICAWOF_PVGENERATION": "pv_capacity_opflex",
            "CIRCUIT_NAME": "feeder_id", # 524
            "SUBID": "division", #JAMACHA, substation
        },
    }

    # -------------------------------------------------------------------------
    # 2. Load Utility Territory Polygons
    # -------------------------------------------------------------------------
    print("Loading utility territories...")

    terri = gpd.read_file(TERRITORY_FILE).to_crs(TARGET_CRS)

    pge_poly  = terri.loc[terri["NAME"] == "PACIFIC GAS & ELECTRIC CO.", "geometry"].iloc[0]
    sce_poly  = terri.loc[terri["NAME"] == "SOUTHERN CALIFORNIA EDISON CO", "geometry"].iloc[0]
    sdge_poly = terri.loc[terri["NAME"] == "SAN DIEGO GAS & ELECTRIC CO", "geometry"].iloc[0]

    # Prepare geometries for fast point-in-polygon
    pge_poly_prep  = prep(pge_poly)
    sce_poly_prep  = prep(sce_poly)
    sdge_poly_prep = prep(sdge_poly)


    # -------------------------------------------------------------------------
    # 3. Load Parcel Points
    # -------------------------------------------------------------------------
    print("Loading parcels...")

    single = gpd.read_parquet(PARCEL_SINGLE)
    multi  = gpd.read_parquet(PARCEL_MULTI)

    parcels = pd.concat([single, multi], ignore_index=True)
    parcels = gpd.GeoDataFrame(parcels, geometry="geometry").to_crs(TARGET_CRS)
    parcels = parcels.reset_index(drop=True)


    parcels["geom_key"] = parcels.geometry.apply(lambda g: g.wkb)
    parcels = (
        parcels
        .sort_values("type")
        .groupby("geom_key", as_index=False)
        .agg({
            "household_units": "sum",  # sum duplicates
            # keep first for all other columns
            "type": "first",
            "value": "first",
            "GEOID": "first",
            "p_ID": "first",
            "code": "first",
            "geometry": "first"
        })
    )

    parcels = parcels.drop(columns=["geom_key"])

    ## -------------------------------------------------------------------------
    # 4. FAST Utility Assignment (Vectorized)
    # -------------------------------------------------------------------------
    print("Assigning parcels to utility territories (fast)...")

    # Prepared geometry is MUCH faster than GeoSeries.within()
    parcels["pge"]  = [pge_poly_prep.contains(pt) for pt in parcels.geometry]
    parcels["sce"]  = [sce_poly_prep.contains(pt) for pt in parcels.geometry]
    parcels["sdge"] = [sdge_poly_prep.contains(pt) for pt in parcels.geometry]

    parcels["utility"] = np.select(
        [parcels["pge"], parcels["sce"], parcels["sdge"]],
        ["pge", "sce", "sdge"],
        default="other"
    )

    parcels = parcels.drop(columns=["pge", "sce", "sdge"])
    parcels = parcels[parcels["utility"] != "other"].copy()
    parcels = parcels.reset_index(drop=True)

    parcels["parcel_id"] = np.arange(len(parcels))


    parcels_by_util = {
        util: parcels[parcels["utility"] == util].copy().reset_index(drop=True)
        for util in UTILITIES
    }
    # -------------------------------------------------------------------------
    # 5. Fast Nearest-Line Join Using STRtree.query_nearest()
    # -------------------------------------------------------------------------
    def nearest_line_join(points, lines):
        points = gpd.GeoDataFrame(points.reset_index(drop=True), geometry="geometry", crs=TARGET_CRS)
        lines  = gpd.GeoDataFrame(lines.reset_index(drop=True), geometry="geometry", crs=TARGET_CRS)

        joined = points.sjoin_nearest(
            lines,
            how="left",
            distance_col="dist_to_line"
        )

        return joined


    # -------------------------------------------------------------------------
    # 6. Process Each Utility
    # -------------------------------------------------------------------------
    joined_results = {}

    for util in UTILITIES:
        print(f"\n--- Processing {util.upper()} ---")

        feeder_path = os.path.join(FEEDER_DIR, f"{util}_ica.parquet")
        feeders = gpd.read_parquet(feeder_path).to_crs(TARGET_CRS)
        feeders = feeders.rename(columns=COLUMN_MAP[util])
        feeders = feeders[["load_capacity", "pv_capacity", "pv_capacity_opflex", "feeder_id", "division", "geometry"]].reset_index(drop=True)

        if util.lower() == "pge":
            capacity_cols = [
                "load_capacity",
                "pv_capacity",
                "pv_capacity_opflex",
            ]
            feeders[capacity_cols] = feeders[capacity_cols].div(1_000)

        pts = parcels_by_util[util]

        if pts.empty:
            print(f"⚠️  No parcels in {util.upper()} territory — skipping nearest join.")
            joined_results[util] = gpd.GeoDataFrame(columns=list(pts.columns) + ["feeder_id", "dist_to_line"])
            continue

        print(f"Running nearest feeder join for {util.upper()}...")
        joined = nearest_line_join(pts, feeders)
        joined_results[util] = joined



    dfs = []
    for util, df in joined_results.items():
        if df is None or df.empty:
            print(f"⚠️  {util.upper()} is empty — skipping.")
            continue

        df = df.copy()
        df["utility"] = util
        dfs.append(df)


    joined_results_df = gpd.GeoDataFrame(
        pd.concat(dfs, ignore_index=True),
        geometry="geometry",
        crs=TARGET_CRS
    )

    # joined_results_df["parcel_id"].duplicated().sum()

    joined_results_df_remove_duplicates = (
        joined_results_df
        .sort_values("dist_to_line")
        .groupby("parcel_id", as_index=False)
        .first()
    )

    # joined_results_df_remove_duplicates["parcel_id"].duplicated().sum()
    joined_results_df_remove_duplicates = joined_results_df_remove_duplicates.drop(columns=["index_right"])

    # joined_results_df_remove_duplicates["load_capacity"].unique()[:20]

    for col in ["load_capacity", "pv_capacity", "pv_capacity_opflex"]:
        joined_results_df_remove_duplicates[col] = pd.to_numeric(
            joined_results_df_remove_duplicates[col], errors="coerce"
        )


    output_path = "../data/capacity.parquet"
    joined_results_df_remove_duplicates.to_parquet(output_path)

if __name__ == "__main__":
    main()

