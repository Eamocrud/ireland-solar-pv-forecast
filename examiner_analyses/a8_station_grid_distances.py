#!/usr/bin/env python3
"""A8: distance from each pyranometer station to the nearest node of (i) the 90-point map sampling grid
(exactly known) and (ii) the bounds of the distance to the nearest HARMONIE-AROME and ECMWF nodes,
whose grid definitions are not published in the API notes (nominal spacing, half the cell diagonal).
Usage: python3 -I a8_station_grid_distances.py --out <dir>
"""
import argparse, os
import numpy as np, pandas as pd
from pyproj import Transformer
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
ST = {"Ballyhaise": (54.0514, -7.3097), "Gurteen": (53.0531, -8.0086),
      "Johnstown Castle": (52.2978, -6.4967), "Malin Head": (55.3722, -7.3389)}
lats = np.linspace(51.3, 55.5, 10); lons = np.linspace(-10.7, -5.5, 9)
gx, gy = T.transform(*np.meshgrid(lons, lats))
gx, gy = gx.ravel(), gy.ravel()
HARM, ECM = 2.5, 9.0     # nominal horizontal grid spacings, km
rows = []
for n, (la, lo) in ST.items():
    x, y = T.transform(lo, la)
    d = np.hypot(gx - x, gy - y) / 1000
    rows.append({"station": n, "nearest_map_sampling_node_km": round(d.min(), 1),
                 "harmonie_max_possible_km": round(HARM * np.sqrt(2) / 2, 1),
                 "ecmwf_max_possible_km": round(ECM * np.sqrt(2) / 2, 1)})
df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, "a8_station_grid_distances.csv"), index=False)
print(df.to_string(index=False))
