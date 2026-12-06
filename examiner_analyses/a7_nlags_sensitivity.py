#!/usr/bin/env python3
"""A7 supplement: is the 12 Oct ITM anomaly a property of the variogram fit? LOO RMSE (all 90 points) of ordinary kriging
with a linear variogram in degrees and in ITM km as the number of lag bins used for the fit changes (PyKrige default 6).
Usage: python3 -I a7_nlags_sensitivity.py --loocv <loocv_points.csv> --out <dir>"""
import argparse, os, numpy as np, pandas as pd
from pykrige.ok import OrdinaryKriging
from pyproj import Transformer
ap = argparse.ArgumentParser(); ap.add_argument("--loocv", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"].reset_index(drop=True)
x, y = T.transform(P.lon.values, P.lat.values); P["xk"] = np.asarray(x) / 1000; P["yk"] = np.asarray(y) / 1000
def loo(g, cols, nl):
    X, Y, kt = g[cols[0]].values, g[cols[1]].values, g.kt.values; pred = np.empty(len(g))
    for i in range(len(g)):
        m = np.ones(len(g), bool); m[i] = False
        pred[i] = OrdinaryKriging(X[m], Y[m], kt[m], variogram_model="linear", nlags=nl, verbose=False).execute("points", X[i:i+1], Y[i:i+1])[0][0]
    return float(np.sqrt(np.mean((pred - kt) ** 2)))
rows = []
for d, g in P.groupby("date"):
    g = g.reset_index(drop=True)
    for nl in (4, 6, 8, 10, 12):
        rows.append(dict(date=d, nlags=nl, deg=loo(g, ("lon", "lat"), nl), itm_km=loo(g, ("xk", "yk"), nl)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "a7_nlags_sensitivity.csv"), index=False)
print(R.pivot(index="date", columns="nlags", values="itm_km").round(3).to_string()); print(R.pivot(index="date", columns="nlags", values="deg").round(3).to_string())
print("pooled (RMSE of day RMSE^2 means; equal n approx):")
for c in ("deg", "itm_km"):
    print(c, R.assign(s=R[c] ** 2).groupby("nlags").s.mean().pow(0.5).round(4).to_dict())
# empirical semivariogram of 12 Oct in degrees and in km
g = P[P.date == "2026-10-12"]
for tag, cols in (("deg", ("lon", "lat")), ("itm_km", ("xk", "yk"))):
    ok = OrdinaryKriging(g[cols[0]].values, g[cols[1]].values, g.kt.values, variogram_model="linear", verbose=False)
    print("12 Oct empirical", tag, "lags", np.round(ok.lags, 2), "semivariance", np.round(ok.semivariance, 4), "fitted", np.round(ok.variogram_model_parameters, 6))
