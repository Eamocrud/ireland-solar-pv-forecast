#!/usr/bin/env python3
"""Redraw the national clear-sky-index map for chosen freeze days from the stored per-point
values, with the production kriging settings (raster.py: ordinary kriging, linear variogram,
lon/lat as planar coordinates, YlOrRd, vmin 0, vmax COLOUR_VMAX = 1.2, land mask).

Usage:
  python3 -I make_fig_example_days.py --map <map_results_dir> --shp <dir with mask/counties shapefiles> \
        --out <figdir> [--days 2026-10-09 2026-10-11] [--dpi 300]

Inputs: loocv_points.csv (field == 'timestamp': production per-point kt, reproduced from the raw
XML to 1e-15 by evaluate_map.py) and loocv_by_day.csv (day statistics and skill). Nothing is fetched.
Differences from the app image: shapefile mask (20 m simplification) instead of mask_polygon.wkb,
the high-water-mark detail layer is omitted, the aspect is corrected for latitude, and the two
days share one colour bar. PyKrige version here is the one installed in the workspace, not
necessarily the production image's.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging
from shapely import contains_xy

VMAX = 1.2          # raster.py COLOUR_VMAX default
GRID_RES = 600      # raster.py GRID_RESOLUTION default
INK = "#222222"


def krige(df, mask_poly):
    minx, miny, maxx, maxy = mask_poly.bounds
    pad = 0.02
    glon = np.linspace(minx - pad, maxx + pad, GRID_RES)
    glat = np.linspace(miny - pad, maxy + pad, GRID_RES)
    lon, lat = np.meshgrid(glon, glat)
    inside = contains_xy(mask_poly, lon, lat)
    ok = OrdinaryKriging(df["lon"].values, df["lat"].values, df["kt"].values,
                         variogram_model="linear", verbose=False, enable_plotting=False)
    z, _ = ok.execute("grid", glon, glat)
    # sanity: ordinary kriging is an exact interpolator at the sample points
    zp, _ = ok.execute("points", df["lon"].values, df["lat"].values)
    err = float(np.max(np.abs(np.asarray(zp) - df["kt"].values)))
    return lon, lat, np.where(inside, z, np.nan), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--shp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", nargs=2, default=["2026-10-09", "2026-10-11"])
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--counties", choices=["dark", "light", "none"], default="dark")
    a = ap.parse_args()
    mapdir, shp, out = Path(a.map), Path(a.shp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pts = pd.read_csv(mapdir / "loocv_points.csv")
    pts = pts[pts["field"] == "timestamp"]
    byday = pd.read_csv(mapdir / "loocv_by_day.csv")
    byday = byday[byday["field"] == "timestamp"].set_index("date")

    mask = gpd.read_file(shp / "mask_polygon_shapefile" / "mask_polygon.shp").to_crs("EPSG:4326")
    counties = gpd.read_file(shp / "counties_shapefile" / "counties.shp").to_crs("EPSG:4326")
    poly = mask.geometry.union_all()
    minx, miny, maxx, maxy = poly.bounds
    pad = 0.15

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 6.9), sharex=True, sharey=True)
    img = None
    for ax, day in zip(axs, a.days):
        d = pts[pts["date"] == day]
        lon, lat, z, err = krige(d, poly)
        print(f"{day}: n={len(d)} kt mean {d.kt.mean():.3f} sd {d.kt.std():.3f} "
              f"min {d.kt.min():.3f} max {d.kt.max():.3f}; max |kriged - kt| at points {err:.2e}; "
              f"skill vs mean {byday.loc[day, 'skill_vs_mean']:.3f}, LOOCV RMSE {byday.loc[day, 'krig_deg_RMSE']:.3f}")
        # no antialiasing / no cell edges, and rasterised, so no seams or lighter cell outlines
        img = ax.pcolormesh(lon, lat, z, cmap="YlOrRd", vmin=0, vmax=VMAX, shading="auto",
                            antialiased=False, linewidth=0, edgecolors="none", rasterized=True, zorder=1)
        if a.counties == "dark":      # darkens rather than lightens the surface colour
            counties.boundary.plot(ax=ax, color="#222222", linewidth=0.3, alpha=0.35, zorder=2)
        elif a.counties == "light":   # as the app
            counties.boundary.plot(ax=ax, color="lightgray", linewidth=0.4, alpha=0.8, zorder=2)
        mask.boundary.plot(ax=ax, color="black", linewidth=0.8, zorder=3)
        ax.scatter(d["lon"], d["lat"], s=7, color="black", edgecolors="white", linewidths=0.3, zorder=5)
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_aspect(1 / np.cos(np.radians(53.4)))
        ax.set_xlabel("Longitude (°)")
        dt = pd.Timestamp(day)
        ax.set_title(f"{dt.day} October {dt.year}\nmean kt {d.kt.mean():.2f}, SD {d.kt.std():.2f}, "
                     f"n = {len(d)}\nskill vs mean of other points {byday.loc[day, 'skill_vs_mean']:.2f}",
                     fontsize=10)
        ax.set_axisbelow(True)         # graticule behind the surface, never over it
        ax.grid(alpha=0.3, zorder=0)
    axs[0].set_ylabel("Latitude (°)")
    axs[1].set_ylabel("")   # geopandas adds "Geodetic latitude [degree]" on the shared axis
    cb = fig.colorbar(img, ax=axs, orientation="horizontal", fraction=0.045, pad=0.1, aspect=40)
    cb.set_label("Clear-sky index kt (daylight mean, 05:30 UTC run)")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"fig_example_days_map.{ext}", dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print("wrote", out / "fig_example_days_map.png")


if __name__ == "__main__":
    main()
