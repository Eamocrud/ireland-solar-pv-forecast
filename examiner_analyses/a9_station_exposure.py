#!/usr/bin/env python3
"""A9: coastal exposure of the four stations from the land-mask polygon (high water mark, whole island).
Usage: python3 -I a9_station_exposure.py --mask <mask_polygon.shp> --out <dir>
Distance to the mask boundary (coast) and the share of land inside circles of 2.5 km and 9 km radius (about one cell of each model)."""
import argparse, os, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point
ap = argparse.ArgumentParser(); ap.add_argument("--mask", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
ITM = "EPSG:2157"; poly = gpd.read_file(a.mask).to_crs(ITM).geometry.union_all()
ST = {"Ballyhaise": (54.0514, -7.3097, 128), "Gurteen": (53.0531, -8.0086, 70), "Johnstown Castle": (52.2978, -6.4967, 69), "Malin Head": (55.3722, -7.3389, 0)}
rows = []
for n, (la, lo, alt) in ST.items():
    pt = gpd.GeoSeries([Point(lo, la)], crs="EPSG:4326").to_crs(ITM).iloc[0]
    r = {"station": n, "altitude_in_forecast_response_m": alt, "inside_mask": bool(poly.contains(pt)), "distance_to_coast_km": round(poly.boundary.distance(pt) / 1000, 1)}
    for rad in (2.5, 9.0):
        c = pt.buffer(rad * 1000, 64); r[f"land_share_{rad}km_radius_pct"] = round(100 * c.intersection(poly).area / c.area, 0)
    rows.append(r)
d = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); d.to_csv(os.path.join(a.out, "a9_station_exposure.csv"), index=False); print(d.to_string(index=False))
