#!/usr/bin/env python3
"""A3/A7: kriging in projected coordinates (Irish Transverse Mercator, EPSG:2157) and the 12 October anomaly.

Usage: python3 -I a3_projected.py --loocv <loocv_points.csv> --mask <mask_polygon.shp> --evalmap <evaluate_map.py> --out <dir>

Three kriging variants are scored by leave-one-out on every map day, all points and land points:
  deg     production: lon/lat degrees as planar coordinates; PyKrige fits the linear variogram in degrees.
  itm_m   ITM metres; PyKrige fits the linear variogram in metres with its default optimiser settings (this is
          the earlier test, 0.143 on 12 Oct).
  itm_km  ITM kilometres (= metres / 1000): the same geometry and a variogram refitted from the data in these units.
          Only the unit changes, which removes the poor parameter scaling of the metre fit (slope about 1e-8 per
          metre against a nugget of about 1e-2). No parameter is carried over from the degree fit.
Also writes the fitted slope and nugget of the full-sample fit for each day and variant, and for 12 Oct the
optimiser's status for the metre fit.
"""
import argparse, importlib.util, os, sys
import numpy as np, pandas as pd, geopandas as gpd
from scipy.optimize import least_squares
from shapely import contains_xy
from pykrige.ok import OrdinaryKriging
from pykrige import core
from pyproj import Transformer

ap = argparse.ArgumentParser()
for k in ("loocv", "mask", "evalmap", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
spec = importlib.util.spec_from_file_location("evaluate_map", a.evalmap); em = importlib.util.module_from_spec(spec)
sys.modules["evaluate_map"] = em; spec.loader.exec_module(em)
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
poly = gpd.read_file(a.mask).to_crs("EPSG:4326").geometry.union_all()
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"].reset_index(drop=True)
P["land"] = contains_xy(poly, P.lon.values, P.lat.values)
x, y = T.transform(P.lon.values, P.lat.values); P["x_m"] = np.asarray(x); P["y_m"] = np.asarray(y)

def fit(xx, yy, kt):
    ok = OrdinaryKriging(xx, yy, kt, variogram_model="linear", verbose=False, enable_plotting=False)
    return ok, float(ok.variogram_model_parameters[0]), float(ok.variogram_model_parameters[1])

def loo(g, scale):
    xs, ys = g.x_m.values / scale, g.y_m.values / scale; kt = g.kt.values; pred = np.full(len(g), np.nan)
    for i in range(len(g)):
        m = np.ones(len(g), bool); m[i] = False
        ok = OrdinaryKriging(xs[m], ys[m], kt[m], variogram_model="linear", verbose=False, enable_plotting=False)
        pred[i] = float(ok.execute("points", xs[i:i + 1], ys[i:i + 1])[0][0])
    return pred

rows, params = [], []
for d, g in P.groupby("date"):
    g = g.reset_index(drop=True)
    g["krig_itm_m"] = g.krig_itm.values                      # stored (identical settings): 892 values
    g["krig_itm_km"] = loo(g, 1000.0)
    rows.append(g)
    for tag, xx, yy in (("deg", g.lon.values, g.lat.values), ("itm_m", g.x_m.values, g.y_m.values), ("itm_km", g.x_m.values / 1000, g.y_m.values / 1000)):
        _, s, n = fit(xx, yy, g.kt.values)
        params.append(dict(date=d, variant=tag, slope=s, nugget=n, slope_per_100km=s * (111.0 if tag == "deg" else (100.0 if tag == "itm_km" else 1e5))))
L = pd.concat(rows, ignore_index=True); L.to_csv(os.path.join(a.out, "a3_loo_points.csv"), index=False)
pd.DataFrame(params).to_csv(os.path.join(a.out, "a3_fitted_variograms.csv"), index=False)

def rm(e): return float(np.sqrt(np.nanmean(np.asarray(e, float) ** 2)))
V = [("krig_deg", "deg (production)"), ("krig_itm_m", "ITM metres, default fit"), ("krig_itm_km", "ITM km (refit)"), ("idw2", "IDW"), ("mean_others", "mean of others")]
byday = []
for d, g in L.groupby("date"):
    for sub, gg in (("all", g), ("land", g[g.land])):
        r = dict(date=d, subset=sub, n=len(gg))
        for c, _ in V: r[c] = rm(gg[c] - gg.kt)
        byday.append(r)
B = pd.DataFrame(byday); B.to_csv(os.path.join(a.out, "a3_by_day.csv"), index=False)
pooled = []
for sub, gg in (("all", L), ("land", L[L.land])):
    r = dict(subset=sub, n=len(gg))
    for c, _ in V: r[c] = rm(gg[c] - gg.kt)
    pooled.append(r)
Pool = pd.DataFrame(pooled); Pool.to_csv(os.path.join(a.out, "a3_pooled.csv"), index=False)
print(Pool.round(4).to_string(index=False))
print(B[B.subset == "all"].round(3).to_string(index=False)); print(B[B.subset == "land"].round(3).to_string(index=False))
for sub in ("all", "land"):
    b = B[B.subset == sub]
    print(sub, "days itm_km < deg:", int((b.krig_itm_km < b.krig_deg).sum()), "| itm_km lowest of (km, idw):", int((b.krig_itm_km < b.idw2).sum()),
          "| deg lowest of (deg, idw):", int((b.krig_deg < b.idw2).sum()))
print(pd.DataFrame(params).pivot(index="date", columns="variant", values="slope_per_100km").round(5).to_string())
print(pd.DataFrame(params).pivot(index="date", columns="variant", values="nugget").round(5).to_string())

# ---- optimiser diagnosis for 12 Oct in metres vs km
g = P[P.date == "2026-10-12"]
for tag, sc in (("metres", 1.0), ("km", 1000.0)):
    ok = OrdinaryKriging(g.x_m.values / sc, g.y_m.values / sc, g.kt.values, variogram_model="linear", verbose=False)
    lags, semi = ok.lags, ok.semivariance
    x0 = [(semi.max() - semi.min()) / (lags.max() - lags.min()), semi.min()]
    res = least_squares(core._variogram_residuals, x0, bounds=([0.0, 0.0], [np.inf, semi.max()]), loss="soft_l1",
                        args=(lags, semi, ok.variogram_function, False))
    print(f"12 Oct fit in {tag}: lags {np.round(lags,0)} semivar {np.round(semi,4)}\n  start slope {x0[0]:.3e} nugget {x0[1]:.4f} -> slope {res.x[0]:.3e} nugget {res.x[1]:.4f}; status {res.status} nfev {res.nfev} cost {res.cost:.3e}; {res.message}")
