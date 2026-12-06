#!/usr/bin/env python3
"""A2: leave-one-out scores on land points only, and a spatial block hold-out, for the national map.

Usage: python3 -I a2_land_block.py --loocv <loocv_points.csv from evaluate_map.py> --mask <mask_polygon.shp> \
           --evalmap <evaluate_map.py> --out <dir>

Inputs: the per-point daily clear-sky index of each map day (loocv_points.csv, field 'timestamp', the production
values reproduced from the raw responses) and the land-mask polygon. Nothing is fetched. Interpolators as in
evaluate_map.py: ordinary kriging with a linear variogram in degrees (production), inverse-distance weighting
(power 2), nearest neighbour, mean of the training points.
* leave-one-out: unchanged predictions (all 90 points as training, minus the held-out one), scored on all
  points and on the 37 land points.
* block hold-out: the 10 x 9 grid is tiled by 2 x 2 blocks of neighbouring nodes (5 x 5 blocks; the last column is
  a 2 x 1 block). Each block is left out in turn, the surface is fitted to the remaining points and scored at the
  block's points. Tiling A starts at node (0, 0); tiling B is shifted by one node as a sensitivity check.
"""
import argparse, importlib.util, os, sys
import numpy as np, pandas as pd, geopandas as gpd
from shapely import contains_xy

ap = argparse.ArgumentParser()
for k in ("loocv", "mask", "evalmap", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
spec = importlib.util.spec_from_file_location("evaluate_map", a.evalmap); em = importlib.util.module_from_spec(spec)
sys.modules["evaluate_map"] = em; spec.loader.exec_module(em)

poly = gpd.read_file(a.mask).to_crs("EPSG:4326").geometry.union_all()
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"].copy()
P["land"] = contains_xy(poly, P.lon.values, P.lat.values)
P["row"] = np.round((P.lat - 51.3) / (4.2 / 9)).astype(int); P["col"] = np.round((P.lon + 10.7) / (5.2 / 8)).astype(int)
M = ["krig_deg", "idw2", "nearest", "mean_others"]

def rm(e): e = np.asarray(e, float); return float(np.sqrt(np.nanmean(e ** 2)))

# ---------------- block hold-out predictions
def block_predictions(P, shift):
    out = []
    for d, g in P.groupby("date"):
        g = g.reset_index(drop=True)
        key = ((g.row + shift) // 2).astype(str) + "_" + ((g.col + shift) // 2).astype(str)
        for k in key.unique():
            te = (key == k).values; tr = ~te
            lon, lat, kt = g.lon.values, g.lat.values, g.kt.values
            try:
                kr = em.krige_points(lon[tr], lat[tr], kt[tr], lon[te], lat[te])
            except Exception:
                kr = np.full(te.sum(), np.nan)
            for j, i in enumerate(np.where(te)[0]):
                out.append(dict(date=d, lat=lat[i], lon=lon[i], land=bool(g.land[i]), kt=kt[i], block=k, n_block=int(te.sum()),
                                krig_deg=float(kr[j]), idw2=em.idw(lon[tr], lat[tr], kt[tr], lon[i], lat[i]),
                                nearest=em.nearest(lon[tr], lat[tr], kt[tr], lon[i], lat[i]), mean_others=float(kt[tr].mean())))
    return pd.DataFrame(out)

BA = block_predictions(P, 0); BB = block_predictions(P, 1)
BA.to_csv(os.path.join(a.out, "a2_block_points_tilingA.csv"), index=False)
BB.to_csv(os.path.join(a.out, "a2_block_points_tilingB.csv"), index=False)

# ---------------- tables
def table(df, label, mask=None):
    g = df if mask is None else df[mask(df)]
    row = {"design": label, "n": len(g)}
    for m in M: row[m + "_RMSE"] = rm(g[m] - g.kt)
    return row
rows = [table(P, "leave-one-out, all points"), table(P, "leave-one-out, land points", lambda d: d.land),
        table(P, "leave-one-out, offshore points", lambda d: ~d.land),
        table(BA, "block hold-out A, all points"), table(BA, "block hold-out A, land points", lambda d: d.land),
        table(BB, "block hold-out B, all points"), table(BB, "block hold-out B, land points", lambda d: d.land)]
T = pd.DataFrame(rows); T.to_csv(os.path.join(a.out, "a2_pooled_rmse.csv"), index=False)
print(T.round(4).to_string(index=False))

# per day
dd = []
for name, df, mask in (("loo_all", P, None), ("loo_land", P, "land"), ("blockA_all", BA, None), ("blockA_land", BA, "land"),
                       ("blockB_all", BB, None), ("blockB_land", BB, "land")):
    g = df if mask is None else df[df.land]
    for d, gd in g.groupby("date"):
        r = {"design": name, "date": d, "n": len(gd), "kt_sd": float(gd.kt.std())}
        for m in M: r[m] = rm(gd[m] - gd.kt)
        r["best_of_krig_idw_nearest"] = min(["krig_deg", "idw2", "nearest"], key=lambda m: r[m])
        r["skill_vs_mean"] = 1 - r["krig_deg"] / r["mean_others"] if r["mean_others"] > 0 else np.nan
        dd.append(r)
D = pd.DataFrame(dd); D.to_csv(os.path.join(a.out, "a2_by_day.csv"), index=False)
cnt = D.groupby("design").apply(lambda g: pd.Series({"days": len(g), "krig_lowest_days": int((g.best_of_krig_idw_nearest == "krig_deg").sum()),
        "krig_beats_idw_days": int((g.krig_deg < g.idw2).sum()), "krig_beats_mean_days": int((g.krig_deg < g.mean_others).sum()),
        "median_krig_RMSE": g.krig_deg.median(), "min_krig_RMSE": g.krig_deg.min(), "max_krig_RMSE": g.krig_deg.max()}), include_groups=False)
cnt.to_csv(os.path.join(a.out, "a2_day_counts.csv")); print(cnt.round(4).to_string())
print(D[D.design.isin(["loo_all", "loo_land", "blockA_all", "blockA_land"])].pivot(index="date", columns="design", values="krig_deg").round(3).to_string())
print(D[D.design == "loo_land"][["date", "n", "krig_deg", "idw2", "nearest", "mean_others", "best_of_krig_idw_nearest", "skill_vs_mean"]].round(3).to_string(index=False))
print(D[D.design == "blockA_all"][["date", "n", "krig_deg", "idw2", "nearest", "mean_others", "best_of_krig_idw_nearest", "skill_vs_mean"]].round(3).to_string(index=False))
