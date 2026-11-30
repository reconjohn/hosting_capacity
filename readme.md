# README.md

# California Electric Grid ICA & Household Capacity Analysis Pipeline

A Python data processing pipeline designed to model housing unit counts across single-family and multi-family residential parcels, intersect parcel-level household estimates with electric utility Integrated Capacity Analysis (ICA) grid data, and compute tract-level weighted capacity statistics.

---

## Overview

This repository processes property points, building footprints, and electric utility feeder capacity datasets across California:

* **`single_family_match_2.py`**: Filters Zillow single-family and condo property points, performs point-in-polygon spatial joins against parcel polygons, incorporates Global Building Atlas building volumes, applies OLS regression to correct coordinate sinkhole errors, and outputs single-family residential parcel centroids with estimated household units.
* **`multi_regression_2.py`**: Identifies multi-family property points, purges single-family and condo parcels, overlays building footprint volumes from the Global Building Atlas, fits an OLS regression model to estimate units per multi-family parcel, and exports multi-family parcel centroids.
* **`capacity.py`**: Combines single-family and multi-family property datasets, assigns parcels to investor-owned utility (IOU) territories (PG&E, SCE, SDG&E), performs nearest-neighbor spatial joins to ICA grid feeder lines, and outputs parcel-level load and PV capacities.
* **`average.py`**: Reads parcel-level grid capacities and calculates household-unit-weighted mean load and PV capacities aggregated at the census tract (`GEOID`) level.

---

## Prerequisites & Installation

Ensure Python 3.8+ is installed along with the required spatial data stack:

```bash
pip install pandas geopandas shapely statsmodels numpy pyarrow