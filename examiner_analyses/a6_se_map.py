#!/usr/bin/env python3
"""A6: kriging standard-error map for one map day, same extent and style as the two-day example map, plus a check of how
well the standard error describes the leave-one-out errors.

Usage: python3 -I a6_se_map.py --loocv <loocv_points.csv> --mask <mask_polygon.shp> --counties <counties.shp> --out <dir> [--day 2026-10-11]

Production kriging: ordinary kriging, linear variogram, lon/lat as planar coordinates, 600 x 600 grid, land mask. The standard error is
the square root of PyKrige's kriging variance. It depends on where the 90 points are and on the fitted variogram, not on the
values at the other points apart from through that fit.
Calibration: for every held-out point on every day in the file, z = (prediction - value) / kriging standard error.
"""
import argparse, os, numpy as np, pandas as pd, geopandas as gpd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pykrige.ok import OrdinaryKriging
from shapely import contains_xy
ap = argparse.ArgumentParser()
for k in ("loocv", "mask", "counties", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--day", default="2026-10-11"); ap.add_argument("--tag", default="frozen"); ap.add_argument("--no-calib", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
VMAX, RES = 1.2, 600
mask = gpd.read_file(a.mask).to_crs("EPSG:4326"); counties = gpd.read_file(a.counties).to_crs("EPSG:4326"); poly = mask.geometry.union_all()
P = pd.read_csv(a.loocv); P = P[P.field == "timestamp"]; d = P[P.date == a.day]
minx, miny, maxx, maxy = poly.bounds; pad = 0.02
glon = np.linspace(minx - pad, maxx + pad, RES); glat = np.linspace(miny - pad, maxy + pad, RES); lon, lat = np.meshgrid(glon, glat)
inside = contains_xy(poly, lon, lat)
ok = OrdinaryKriging(d.lon.values, d.lat.values, d.kt.values, variogram_model="linear", verbose=False)
z, ss = ok.execute("grid", glon, glat); se = np.sqrt(np.clip(ss, 0, None))
z = np.where(inside, z, np.nan); se = np.where(inside, se, np.nan)
print(f"{a.day}: variogram slope {ok.variogram_model_parameters[0]:.5f}, nugget {ok.variogram_model_parameters[1]:.5f}; "
      f"SE on land min {np.nanmin(se):.3f} median {np.nanmedian(se):.3f} max {np.nanmax(se):.3f}; kt SD of points {d.kt.std():.3f}")
pd.DataFrame({"day": [a.day], "slope": [ok.variogram_model_parameters[0]], "nugget": [ok.variogram_model_parameters[1]], "se_min": [np.nanmin(se)],
              "se_median": [np.nanmedian(se)], "se_max": [np.nanmax(se)], "point_sd": [d.kt.std()]}).to_csv(os.path.join(a.out, f"a6_se_summary_{a.tag}.csv"), index=False)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "text.color": "black"})
def panel(ax, field, cmap, vmin, vmax):
    im = ax.pcolormesh(lon, lat, field, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", antialiased=False, linewidth=0, edgecolors="none", rasterized=True, zorder=1)
    counties.boundary.plot(ax=ax, color="#222222", linewidth=0.3, alpha=0.35, zorder=2); mask.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=3)
    ax.scatter(d.lon, d.lat, s=7, color="black", edgecolors="white", linewidths=0.3, zorder=5)
    ax.set_xlim(minx - 0.15, maxx + 0.15); ax.set_ylim(miny - 0.15, maxy + 0.15); ax.set_aspect(1 / np.cos(np.radians(53.4)))
    ax.set_xlabel("Longitude (°)"); ax.set_axisbelow(True); ax.grid(alpha=0.3, zorder=0); return im
dt = pd.Timestamp(a.day)
# single panel: standard error
fig, ax = plt.subplots(figsize=(5.2, 6.9)); im = panel(ax, se, "Blues", 0, np.nanmax(se)); ax.set_ylabel("Latitude (°)")
ax.set_title(f"{dt.day} October {dt.year}", fontsize=10); ax.set_ylabel("Latitude (°)")
cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.1, aspect=30); cb.set_label("Kriging standard error of kt")
for ext in ("png", "pdf"): fig.savefig(os.path.join(a.out, f"a6_se_map_{a.tag}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
# two panels: kt and its standard error (same extent)
fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.9), sharex=True, sharey=True)
i1 = panel(axs[0], z, "YlOrRd", 0, VMAX); i2 = panel(axs[1], se, "Blues", 0, np.nanmax(se))
axs[0].set_ylabel("Latitude (°)"); axs[0].set_title(f"Kriged clear-sky index, {dt.day} October {dt.year}", fontsize=10); axs[1].set_title("Kriging standard error", fontsize=10)
fig.colorbar(i1, ax=axs[0], orientation="horizontal", fraction=0.045, pad=0.1, aspect=30).set_label("Clear-sky index kt")
fig.colorbar(i2, ax=axs[1], orientation="horizontal", fraction=0.045, pad=0.1, aspect=30).set_label("Kriging standard error of kt")
fig.savefig(os.path.join(a.out, f"a6_kt_and_se_{a.tag}.png"), dpi=300, bbox_inches="tight", facecolor="white")

if not a.no_calib:
    rows = []
    for day, g in P.groupby("date"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            m = np.ones(len(g), bool); m[i] = False
            o = OrdinaryKriging(g.lon.values[m], g.lat.values[m], g.kt.values[m], variogram_model="linear", verbose=False)
            p, v = o.execute("points", g.lon.values[i:i + 1], g.lat.values[i:i + 1])
            rows.append(dict(date=day, lat=g.lat[i], lon=g.lon[i], kt=g.kt[i], pred=float(p[0]), se=float(np.sqrt(max(v[0], 0)))))
    C = pd.DataFrame(rows); C["err"] = C.pred - C.kt; C["z"] = C.err / C.se; C.to_csv(os.path.join(a.out, f"a6_loo_se_{a.tag}.csv"), index=False)
    print("calibration over", len(C), "held-out points:", "mean SE", round(C.se.mean(), 4), "RMSE", round(float(np.sqrt((C.err**2).mean())), 4),
          "| RMS z", round(float(np.sqrt((C.z**2).mean())), 3), "| share |z|<1.96", round(float((C.z.abs() < 1.96).mean()), 3), "| share |z|<1", round(float((C.z.abs() < 1).mean()), 3))
    by = C.groupby("date").apply(lambda t: pd.Series({"mean_SE": t.se.mean(), "RMSE": np.sqrt((t.err ** 2).mean()), "RMS_z": np.sqrt((t.z ** 2).mean()), "cover95": (t.z.abs() < 1.96).mean()}), include_groups=False)
    by.to_csv(os.path.join(a.out, f"a6_calibration_by_day_{a.tag}.csv")); print(by.round(3).to_string())
