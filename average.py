import os
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.strtree import STRtree
from shapely.prepared import prep

def main():

    capa_path  = "../data/capacity.parquet"
    tp  = gpd.read_parquet(capa_path)

    # convert divition to substation id
    mask = tp["utility"] == "pge"
    tp.loc[mask, "division"] = (
        tp.loc[mask, "feeder_id"]
        .astype(str)
        .str[:5]
    )

    # tp[["feeder_id"]].drop_duplicates().shape[0] # unique feeder count
    # tp["division"].nunique() # unique substation count
    # tp["GEOID"].nunique() # unique tract count
    # tp.columns

   
    # tp = tp[tp["utility"] == "sdge"]


    def wmean(x, w):
        return (x * w).sum() / w.sum() if w.sum() != 0 else np.nan

    # Weighted means by division
    grouped = (
        tp.groupby("GEOID")
        .apply(lambda g: pd.Series({
            "load_capacity_wmean": wmean(g["load_capacity"], g["household_units"]),
            "pv_capacity_wmean": wmean(g["pv_capacity"], g["household_units"]),
            "pv_capacity_opflex_wmean": wmean(g["pv_capacity_opflex"], g["household_units"]),
            "total_units": g["household_units"].sum()
        }))
        .reset_index()
    )

    output_path = "../data/capacity_average.parquet"
    # output_path = r"C:\temp\capacity_average.parquet"

    if os.path.exists(output_path):
            os.remove(output_path)

    grouped.to_parquet(output_path)

   

if __name__ == "__main__":
    main()


