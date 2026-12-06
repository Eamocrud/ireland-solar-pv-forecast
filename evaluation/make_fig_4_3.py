#!/usr/bin/env python3
"""Figure 4.3: the 90 sampling points of the national map, the land mask and the four
verification stations on one map (single panel, ITM / EPSG:2157).

Usage:
  python3 -I make_fig_4_3.py --shp <dir holding mask_polygon_shapefile/, counties_shapefile/> \
                             --out <figdir> [--dpi 300]

Inputs: the same mask polygon and county boundaries the production map uses (WGS84
shapefiles from prepare_boundaries.py); the grid is rebuilt from raster.py's constants
(LAT 51.3-55.5 x10, LON -10.7 to -5.5 x9); stations are the CMP11 sites in
evaluate_forecasts.py. Nothing is fetched. Styling follows make_plots.py.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from shapely.geometry import LineString, Point

# --- constants copied from raster.py / evaluate_forecasts.py (kept in step by hand) ---
LAT_MIN, LAT_MAX, N_LAT = 51.3, 55.5, 10
LON_MIN, LON_MAX, N_LON = -10.7, -5.5, 9
STATIONS = {"Ballyhaise": (54.0514, -7.3097), "Gurteen": (53.0531, -8.0086),
            "Johnstown Castle": (52.2978, -6.4967), "Malin Head": (55.3722, -7.3389)}
# label offsets in points (dx, dy) and alignment, chosen to stay clear of the grid markers
LABEL = {"Ballyhaise": (10, -17, "left"), "Gurteen": (10, -17, "left"),
         "Johnstown Castle": (-12, 9, "right"), "Malin Head": (12, -4, "left")}

BLUE, ORANGE, INK = "steelblue", "orange", "#222222"
LAND, SEA, COUNTY = "#f2efe8", "#ffffff", "#b9b9b9"
ITM = "EPSG:2157"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    shp, out = Path(a.shp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    mask = gpd.read_file(shp / "mask_polygon_shapefile" / "mask_polygon.shp").to_crs(ITM)
    counties = gpd.read_file(shp / "counties_shapefile" / "counties.shp").to_crs(ITM)

    lats = np.linspace(LAT_MIN, LAT_MAX, N_LAT)
    lons = np.linspace(LON_MIN, LON_MAX, N_LON)
    pts = gpd.GeoDataFrame(
        {"lat": [la for la in lats for _ in lons], "lon": [lo for _ in lats for lo in lons]},
        geometry=[Point(lo, la) for la in lats for lo in lons], crs="EPSG:4326").to_crs(ITM)
    land = mask.geometry.union_all()
    pts["on_land"] = pts.geometry.within(land)
    st = gpd.GeoDataFrame({"name": list(STATIONS)},
                          geometry=[Point(v[1], v[0]) for v in STATIONS.values()],
                          crs="EPSG:4326").to_crs(ITM)
    n_land = int(pts.on_land.sum())
    print(f"grid points: {len(pts)}; inside land mask: {n_land}; offshore or outside: {len(pts) - n_land}")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, ax = plt.subplots(figsize=(6.6, 8.4))
    ax.set_facecolor(SEA)

    mask.plot(ax=ax, facecolor=LAND, edgecolor="none", zorder=1)
    counties.boundary.plot(ax=ax, color=COUNTY, linewidth=0.5, zorder=2)
    mask.boundary.plot(ax=ax, color="#555555", linewidth=0.8, zorder=3)

    # graticule: 1 degree lines, drawn as projected polylines, labelled on the frame
    glons = np.arange(-11, -5, 1.0)
    glats = np.arange(52, 56, 1.0)
    dense = np.linspace(51.0, 55.8, 60), np.linspace(-11.0, -5.0, 60)
    for lo in glons:
        ln = gpd.GeoSeries([LineString([(lo, la) for la in dense[0]])], crs="EPSG:4326").to_crs(ITM)
        ln.plot(ax=ax, color="#d0d0d0", linewidth=0.5, linestyle=(0, (4, 4)), zorder=0)
    for la in glats:
        ln = gpd.GeoSeries([LineString([(lo, la) for lo in dense[1]])], crs="EPSG:4326").to_crs(ITM)
        ln.plot(ax=ax, color="#d0d0d0", linewidth=0.5, linestyle=(0, (4, 4)), zorder=0)

    sea = pts[~pts.on_land]
    lnd = pts[pts.on_land]
    ax.scatter(sea.geometry.x, sea.geometry.y, s=16, facecolors="none", edgecolors=BLUE,
               linewidths=0.8, alpha=0.9, zorder=4)
    ax.scatter(lnd.geometry.x, lnd.geometry.y, s=18, color=BLUE, edgecolors="white",
               linewidths=0.4, zorder=5)
    ax.scatter(st.geometry.x, st.geometry.y, s=95, marker="D", color=ORANGE, edgecolors="black",
               linewidths=0.9, zorder=7)
    for _, r in st.iterrows():
        dx, dy, ha = LABEL[r["name"]]
        ax.annotate(r["name"], (r.geometry.x, r.geometry.y), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=9, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # frame: extent from the mask plus a margin
    minx, miny, maxx, maxy = mask.total_bounds
    padx, pady = 25000, 25000
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    ax.set_aspect("equal")

    # degree labels on the frame (positions from the projected graticule)
    def itm(lon, lat):
        p = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(ITM).iloc[0]
        return p.x, p.y
    ax.set_xticks([itm(lo, 51.4)[0] for lo in glons])
    ax.set_xticklabels([f"{abs(int(lo))}°W" for lo in glons])
    ax.set_yticks([itm(-10.9, la)[1] for la in glats])
    ax.set_yticklabels([f"{int(la)}°N" for la in glats])
    ax.tick_params(length=3)
    ax.set_xlabel("")   # geopandas adds "Easting/Northing [metre]"; ticks here are degrees
    ax.set_ylabel("")
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)

    # scale bar (100 km, ITM metres) and north arrow (grid north)
    x0 = ax.get_xlim()[1] - 175000
    y0 = ax.get_ylim()[0] + 28000
    ax.plot([x0, x0 + 100000], [y0, y0], color="black", linewidth=2.5, solid_capstyle="butt", zorder=9)
    ax.text(x0 + 50000, y0 + 8000, "100 km", ha="center", va="bottom", fontsize=9, zorder=9)
    ax.annotate("N", xy=(0.93, 0.95), xytext=(0.93, 0.885), xycoords="axes fraction",
                ha="center", va="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))

    handles = [
        Line2D([], [], marker="o", ls="", markerfacecolor=BLUE, markeredgecolor="white",
               markersize=7, label=f"Sampling point on land ({n_land})"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=BLUE,
               markersize=7, label=f"Sampling point offshore ({len(pts) - n_land})"),
        Line2D([], [], marker="D", ls="", markerfacecolor=ORANGE, markeredgecolor="black",
               markersize=8, label="Verification station (CMP11)"),
        Line2D([], [], color="#555555", lw=1.2, label="Land mask (map extent)"),
        Line2D([], [], color=COUNTY, lw=1.0, label="County boundary"),
    ]
    # legend below the frame so it never hides sampling points
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2,
              fontsize=8.5, frameon=True, framealpha=0.95, edgecolor="#cccccc",
              borderpad=0.7, labelspacing=0.5, columnspacing=1.8)
    ax.text(0.5, -0.20,
            "ITM (EPSG:2157); 90-point sampling grid, 10 × 9; graticule at 1° (dashed)",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#555555")

    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"fig_4_3_grid_mask_stations.{ext}", dpi=a.dpi, bbox_inches="tight",
                    facecolor="white")
    print("wrote", out / "fig_4_3_grid_mask_stations.png")


if __name__ == "__main__":
    main()
