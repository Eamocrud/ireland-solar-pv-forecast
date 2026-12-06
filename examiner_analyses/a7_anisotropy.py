#!/usr/bin/env python3
"""A7 supplement: directional structure of the 12 Oct field and the effect of a geometric anisotropy.
Usage: python3 -I a7_anisotropy.py --loocv <loocv_points.csv> --out <dir>
(a) Directional empirical semivariance (ITM km) for east-west pairs (within 30 deg of E-W) and north-south pairs
    (within 30 deg of N-S), 0-150, 150-300, 300-450 km, for 12 Oct and for each other day.
(b) LOO RMSE in ITM km with the east-west axis stretched by a factor s (s = 1 isotropic; s = 1.67 reproduces the
    degree metric's distortion) using the same linear variogram fit.
"""
import argparse, os, numpy as np, pandas as pd
from pykrige.ok import OrdinaryKriging
from pyproj import Transformer
ap = argparse.ArgumentParser(); ap.add_argument("--loocv", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"].reset_index(drop=True)
x, y = T.transform(P.lon.values, P.lat.values); P["xk"] = np.asarray(x) / 1000; P["yk"] = np.asarray(y) / 1000
def direc(g):
    X, Y, K = g.xk.values, g.yk.values, g.kt.values; out = {}
    i, j = np.triu_indices(len(g), 1); dx, dy = X[j] - X[i], Y[j] - Y[i]; h = np.hypot(dx, dy); ang = np.degrees(np.arctan2(np.abs(dy), np.abs(dx)))
    sv = 0.5 * (K[j] - K[i]) ** 2
    for name, sel in (("EW", ang < 30), ("NS", ang > 60)):
        for lo, hi in ((0, 150), (150, 300), (300, 450)):
            m = sel & (h >= lo) & (h < hi); out[f"{name}_{lo}-{hi}"] = (float(sv[m].mean()) if m.any() else np.nan, int(m.sum()))
    return out
rows = []
for d, g in P.groupby("date"):
    r = {"date": d}
    for k, (v, n) in direc(g).items(): r[k] = round(v, 4); r["n_" + k] = n
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(os.path.join(a.out, "a7_directional_semivariance.csv"), index=False)
print(D[["date"] + [c for c in D.columns if c.startswith(("EW_", "NS_"))]].to_string(index=False))
def loo2(g, s):   # x multiplied by s: east-west distances look s times larger
    X, Y, kt = g.xk.values * s, g.yk.values, g.kt.values; pred = np.empty(len(g))
    for i in range(len(g)):
        m = np.ones(len(g), bool); m[i] = False
        pred[i] = OrdinaryKriging(X[m], Y[m], kt[m], variogram_model="linear", verbose=False).execute("points", X[i:i+1], Y[i:i+1])[0][0]
    return float(np.sqrt(np.mean((pred - kt) ** 2)))
rows = []
for d, g in P.groupby("date"):
    g = g.reset_index(drop=True)
    rows.append(dict(date=d, **{f"EWx{s}": loo2(g, s) for s in (0.6, 1.0, 1.67, 2.5)}))
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "a7_anisotropy_loo.csv"), index=False)
print(R.round(3).to_string(index=False))
print("pooled", {c: round(float(np.sqrt((R[c] ** 2).mean())), 4) for c in R.columns if c.startswith("EW")})
