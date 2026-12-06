#!/usr/bin/env python3
"""A5: empirical variograms (ITM metres) for a clear, an overcast and the anomalous map day, with linear, spherical
and exponential models, and the leave-one-out consequence of each model.

Usage: python3 -I a5_variograms.py --loocv <loocv_points.csv> --out <dir> [--days 2026-10-17 2026-10-14 2026-10-12] [--loo-days all|<n>]

* Empirical semivariance: 90 daily points (loocv_points.csv, field 'timestamp'), ITM metres, 12 equal-width bins from 0 to the
  maximum distance (pair counts reported).
* Models: PyKrige ordinary kriging with variogram_model 'linear', 'spherical', 'exponential'; the parameters are those PyKrige
  fits itself (default 6 bins, soft-L1 least squares, no weighting), i.e. what the map would use. Distances in metres.
* Fit quality: pair-weighted RMSE of each fitted model against the 12-bin empirical semivariance.
* Leave-one-out RMSE of kriging with each model (all points and land points) for every day in the file.
"""
import argparse, os, numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pykrige.ok import OrdinaryKriging
from pykrige import variogram_models as vm
from pyproj import Transformer
from shapely import contains_xy
ap = argparse.ArgumentParser(); ap.add_argument("--loocv", required=True); ap.add_argument("--out", required=True); ap.add_argument("--mask", required=True)
ap.add_argument("--days", nargs=3, default=["2026-10-17", "2026-10-14", "2026-10-12"]); ap.add_argument("--no-loo", action="store_true"); ap.add_argument("--tag", default="frozen")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"].reset_index(drop=True)
x, y = T.transform(P.lon.values, P.lat.values); P["x"] = np.asarray(x); P["y"] = np.asarray(y)
P["land"] = contains_xy(gpd.read_file(a.mask).to_crs("EPSG:4326").geometry.union_all(), P.lon.values, P.lat.values)
FUN = {"linear": vm.linear_variogram_model, "spherical": vm.spherical_variogram_model, "exponential": vm.exponential_variogram_model}

def empirical(g, nb=12):
    X, Y, K = g.x.values, g.y.values, g.kt.values; i, j = np.triu_indices(len(g), 1)
    h = np.hypot(X[j] - X[i], Y[j] - Y[i]); sv = 0.5 * (K[j] - K[i]) ** 2
    edges = np.linspace(0, h.max(), nb + 1); b = np.clip(np.digitize(h, edges) - 1, 0, nb - 1)
    return pd.DataFrame([dict(lag_m=h[b == k].mean(), semivar=sv[b == k].mean(), pairs=int((b == k).sum())) for k in range(nb) if (b == k).any()])

def fits(g):
    out = {}
    for m in FUN:
        ok = OrdinaryKriging(g.x.values, g.y.values, g.kt.values, variogram_model=m, verbose=False)
        out[m] = list(ok.variogram_model_parameters)
    return out

rows, curves = [], {}
for d in a.days:
    g = P[P.date == d]; E = empirical(g); F = fits(g); curves[d] = (E, F, g)
    for m, p in F.items():
        pred = FUN[m](p, E.lag_m.values); w = E.pairs.values
        rows.append(dict(date=d, kt_mean=g.kt.mean(), kt_sd=g.kt.std(), model=m, parameters=";".join(f"{v:.6g}" for v in p),
                         fit_RMSE_vs_12bins=float(np.sqrt(np.average((pred - E.semivar.values) ** 2, weights=w)))))
    E.assign(date=d).to_csv(os.path.join(a.out, f"a5_empirical_{a.tag}_{d}.csv"), index=False)
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, f"a5_model_fits_{a.tag}.csv"), index=False); print(R.round(5).to_string(index=False))

# ---- figure
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
                     "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})
fig, axs = plt.subplots(1, 3, figsize=(6.6, 3.0), sharex=True)
sty = {"linear": ("black", "-"), "spherical": ("#1f77b4", "--"), "exponential": ("#d62728", ":")}
for ax, d, lab in zip(axs, a.days, ["Clear day", "Overcast day", "Anomaly day"]):
    E, F, g = curves[d]; hh = np.linspace(0, E.lag_m.max() * 1.02, 200)
    ax.scatter(E.lag_m / 1000, E.semivar, s=np.clip(E.pairs / 15, 6, 40), color="0.45", zorder=3)
    for m, p in F.items():
        ax.plot(hh / 1000, FUN[m](p, hh), color=sty[m][0], ls=sty[m][1], lw=1.5, label=m)
    dt = pd.Timestamp(d); ax.set_title(f"{lab}\n{dt.day} Oct, mean kt {g.kt.mean():.2f}", fontsize=9)
    ax.set_xlabel("Lag (km)"); ax.grid(alpha=0.3)
axs[0].set_ylabel("Semivariance of kt")
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(a.out, f"a5_variograms_{a.tag}.png"), dpi=300, facecolor="white"); print("figure written")

# ---- leave-one-out with each model
if not a.no_loo:
    res = []
    for d, g in P.groupby("date"):
        g = g.reset_index(drop=True); pred = {m: np.empty(len(g)) for m in FUN}
        for m in FUN:
            for i in range(len(g)):
                k = np.ones(len(g), bool); k[i] = False
                ok = OrdinaryKriging(g.x.values[k] / 1000, g.y.values[k] / 1000, g.kt.values[k], variogram_model=m, verbose=False)
                pred[m][i] = ok.execute("points", g.x.values[i:i + 1] / 1000, g.y.values[i:i + 1] / 1000)[0][0]
        for m in FUN:
            for sub, mk in (("all", np.ones(len(g), bool)), ("land", g.land.values)):
                res.append(dict(date=d, model=m, subset=sub, n=int(mk.sum()), RMSE=float(np.sqrt(np.mean((pred[m][mk] - g.kt.values[mk]) ** 2)))))
    L = pd.DataFrame(res); L.to_csv(os.path.join(a.out, f"a5_loo_by_model_{a.tag}.csv"), index=False)
    pool = L.assign(se=L.RMSE ** 2 * L.n).groupby(["model", "subset"]).apply(lambda t: np.sqrt(t.se.sum() / t.n.sum()), include_groups=False).unstack()
    print(pool.round(4)); piv = L[L.subset == "all"].pivot(index="date", columns="model", values="RMSE")
    print("days lowest:", piv.idxmin(axis=1).value_counts().to_dict()); pool.to_csv(os.path.join(a.out, f"a5_loo_pooled_{a.tag}.csv"))
