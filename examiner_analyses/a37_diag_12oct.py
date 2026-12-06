#!/usr/bin/env python3
"""A7: per-fold fitted variogram parameters and errors for 12 and 13 Oct, in degrees and in ITM metres
(leave-one-out, linear variogram, PyKrige default fit). Run from this folder; reads ../map_base/loocv_points.csv
(the output of evaluate_map.py on the 18 Oct freeze) and ../evaluate_map.py. Writes a7_folds_<date>.csv."""
import importlib.util, sys, numpy as np, pandas as pd
from pykrige.ok import OrdinaryKriging
from pyproj import Transformer
spec = importlib.util.spec_from_file_location("em", "../evaluate_map.py"); em = importlib.util.module_from_spec(spec); sys.modules["em"] = em; spec.loader.exec_module(em)
P = pd.read_csv("../map_base/loocv_points.csv"); P = P[P.field == "timestamp"]
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
for day in ("2026-10-12", "2026-10-13"):
    g = P[P.date == day].reset_index(drop=True)
    x, y = T.transform(g.lon.values, g.lat.values); x = np.asarray(x); y = np.asarray(y)
    rows = []
    for i in range(len(g)):
        m = np.ones(len(g), bool); m[i] = False
        okd = OrdinaryKriging(g.lon.values[m], g.lat.values[m], g.kt.values[m], variogram_model="linear", verbose=False)
        oki = OrdinaryKriging(x[m], y[m], g.kt.values[m], variogram_model="linear", verbose=False)
        rows.append(dict(i=i, lat=g.lat[i], lon=g.lon[i], kt=g.kt[i], pred_deg=g.krig_deg[i], pred_itm=g.krig_itm[i],
                         slope_deg=okd.variogram_model_parameters[0], nug_deg=okd.variogram_model_parameters[1],
                         slope_itm=oki.variogram_model_parameters[0], nug_itm=oki.variogram_model_parameters[1],
                         slope_itm_per_deg_equiv=oki.variogram_model_parameters[0] * 111e3))
    R = pd.DataFrame(rows); R["err_deg"] = R.pred_deg - R.kt; R["err_itm"] = R.pred_itm - R.kt
    print(day, "RMSE deg %.3f itm %.3f" % (np.sqrt((R.err_deg**2).mean()), np.sqrt((R.err_itm**2).mean())))
    print(R[["slope_deg","nug_deg","slope_itm","nug_itm","slope_itm_per_deg_equiv"]].describe().round(8).to_string())
    print("worst folds (itm)"); print(R.reindex(R.err_itm.abs().sort_values(ascending=False).index).head(8)[["lat","lon","kt","pred_deg","pred_itm","err_deg","err_itm","nug_itm","slope_itm"]].round(4).to_string())
    R.to_csv(f"a7_folds_{day}.csv", index=False)
