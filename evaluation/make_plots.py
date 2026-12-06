#!/usr/bin/env python3
"""
make_plots.py -- figures for Chapter 5 in the style of the web application's charts
(matplotlib; steelblue and orange; light grid at alpha 0.3; 10 x 4 inch canvases).

Usage (from a different working directory, with -I):
    python3 -I make_plots.py --verif <verification_results_dir> --map <map_results_dir> --out <figure_dir>

--verif is the output folder of evaluate_forecasts.py (paired_entries.csv, lag_scan.csv, lead_metrics.csv)
--map   is the output folder of evaluate_map.py (loocv_points.csv, loocv_by_day.csv, stations_by_day.csv)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE = "steelblue"      # as app.py's bar chart
ORANGE = "orange"       # as app.py's line chart
GREY = "#8a8a8a"
INK = "#222222"
DPI = 200
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#666666", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def one_to_one(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=1.0, ls="--", zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)


def txt(ax, e, o, extra=""):
    ok = ~(np.isnan(e) | np.isnan(o))
    e, o = np.asarray(e)[ok], np.asarray(o)[ok]
    err = e - o
    r = np.corrcoef(e, o)[0, 1]
    s = (f"n = {len(e)}{extra}\nMBE (f \u2212 o) = {err.mean():+.3g}\nRMSE = {np.sqrt((err ** 2).mean()):.3g}\nr = {r:.2f}")
    ax.text(0.04, 0.96, s, transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))


def save(fig, out, name):
    fig.tight_layout()
    p = os.path.join(out, name)
    fig.savefig(p, dpi=DPI, facecolor="white")
    plt.close(fig)
    print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verif", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ------------------------------------------------------------------ 1. GHI scatter by model
    d = pd.read_csv(os.path.join(a.verif, "paired_entries.csv"))
    d = d.dropna(subset=["obs_preceding", "ghi_f"])
    h = d[d.model == "harmonie"]
    e = d[d.model == "ecmwf"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    hi = int(np.ceil(max(d.ghi_f.max(), d.obs_preceding.max()) / 100.0) * 100)
    ax = axs[0]
    ax.scatter(h.ghi_f, h.obs_preceding, s=12, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.3,
               label="hourly", zorder=3)
    one_to_one(ax, 0, hi)
    ax.set_title("HARMONIE-AROME (hourly)", fontsize=10)
    ax.set_xlabel("Forecast GHI (W/m$^2$)")
    ax.set_ylabel("Observed GHI, preceding-interval mean (W/m$^2$)")
    txt(ax, h.ghi_f.values, h.obs_preceding.values)
    ax = axs[1]
    for sp, mk, lab in ((1, "o", "hourly"), (3, "s", "3-hourly"), (6, "^", "6-hourly")):
        g = e[e.spacing_h == sp]
        ax.scatter(g.ghi_f, g.obs_preceding, s=14 if sp == 1 else 18, marker=mk, color=ORANGE, alpha=0.7,
                   edgecolor="#8a5a00", linewidth=0.4, label=f"{lab} (n = {len(g)})", zorder=3)
    one_to_one(ax, 0, hi)
    ax.set_title("ECMWF (hourly, 3-hourly, 6-hourly entries)", fontsize=10)
    ax.set_xlabel("Forecast GHI (W/m$^2$)")
    txt(ax, e.ghi_f.values, e.obs_preceding.values)
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    fig.suptitle("Forecast against observed GHI at the four pyranometer stations", fontsize=11)
    save(fig, a.out, "fig_scatter_ghi_by_model.png")

    # ------------------------------------------------------------------ 2. clear-sky index scatter
    k = d.dropna(subset=["kt_f", "kt_o"])
    kh, ke = k[k.model == "harmonie"], k[k.model == "ecmwf"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    ax = axs[0]
    ax.scatter(kh.kt_f, kh.kt_o, s=12, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.3, zorder=3)
    one_to_one(ax, 0, 1.4)
    ax.set_title("HARMONIE-AROME (hourly)", fontsize=10)
    ax.set_xlabel("Forecast clear-sky index")
    ax.set_ylabel("Observed clear-sky index")
    txt(ax, kh.kt_f.values, kh.kt_o.values)
    ax = axs[1]
    ax.scatter(ke.kt_f, ke.kt_o, s=14, color=ORANGE, alpha=0.7, edgecolor="#8a5a00", linewidth=0.4, zorder=3)
    one_to_one(ax, 0, 1.4)
    ax.set_title("ECMWF (all entries)", fontsize=10)
    ax.set_xlabel("Forecast clear-sky index")
    txt(ax, ke.kt_f.values, ke.kt_o.values)
    fig.suptitle("Clear-sky index removes the daily cycle: forecast against observed", fontsize=11)
    save(fig, a.out, "fig_scatter_kt_by_model.png")

    # ------------------------------------------------------------------ 3. lag scan
    ls = pd.read_csv(os.path.join(a.verif, "lag_scan.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    ax.plot(ls.lag_min, ls.RMSE, color=ORANGE, lw=1.8, marker="o", ms=4, zorder=3)
    i = ls.RMSE.idxmin()
    ax.scatter([ls.lag_min[i]], [ls.RMSE[i]], s=60, color="white", edgecolor=INK, zorder=4)
    ax.annotate(f"minimum {ls.RMSE[i]:.1f} W/m$^2$ at {int(ls.lag_min[i])} min", (ls.lag_min[i], ls.RMSE[i]),
                xytext=(0.5, 0.55), textcoords="axes fraction", ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlabel("Shift of the 60-minute observation window (min)")
    ax.set_ylabel("RMSE (W/m$^2$)")
    ax.grid(True, alpha=0.3)
    ax = axs[1]
    ax.plot(ls.lag_min, ls["corr"], color=BLUE, lw=1.8, marker="o", ms=4, zorder=3)
    j = ls["corr"].idxmax()
    ax.scatter([ls.lag_min[j]], [ls["corr"][j]], s=60, color="white", edgecolor=INK, zorder=4)
    ax.set_xlabel("Shift of the 60-minute observation window (min)")
    ax.set_ylabel("Correlation")
    ax.grid(True, alpha=0.3)
    fig.suptitle("Timing test: hourly HARMONIE-AROME forecast against a sliding observation window "
                 f"(n = {int(ls.n.iloc[0])})", fontsize=11)
    save(fig, a.out, "fig_lag_scan.png")

    # ------------------------------------------------------------------ 4. RMSE by lead window (forecast vs baseline)
    lm = pd.read_csv(os.path.join(a.verif, "lead_metrics.csv"))
    lm["_lo"] = lm.lead_h.astype(str).str.extract(r"\[(\d+)")[0].astype(int)
    lm["_m"] = (lm.model != "harmonie").astype(int)
    lm = lm.sort_values(["_m", "_lo", "spacing_min"]).reset_index(drop=True)
    labs = []
    for _, r in lm.iterrows():
        lo, hi_ = [int(float(x)) for x in str(r.lead_h).strip("[)").split(",")]
        mdl = "HARMONIE" if r.model == "harmonie" else "ECMWF"
        labs.append(f"{mdl}\n{int(r.spacing_min // 60)} h steps\n{lo}\u2013{hi_} h\nn={int(r.n)}\n{int(r.n_days)} days")
    x = np.arange(len(lm))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w / 2, lm.RMSE, w, color=BLUE, alpha=0.8, label="Met Éireann forecast", zorder=3)
    ax.bar(x + w / 2, lm.RMSE_baseline, w, color=ORANGE, alpha=0.8, label="Smart persistence", zorder=3)
    for xi, (r_f, r_b, sk) in enumerate(zip(lm.RMSE, lm.RMSE_baseline, lm.skill)):
        ax.text(xi, max(r_f, r_b) + 3, f"skill {sk:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylim(0, lm[["RMSE", "RMSE_baseline"]].max().max() * 1.15)
    ax.set_ylabel("RMSE (W/m$^2$)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Error by model and lead window, against the persistence baseline", fontsize=11)
    save(fig, a.out, "fig_rmse_by_lead_window.png")

    # ------------------------------------------------------------------ 5. map LOOCV scatter
    lo_ = pd.read_csv(os.path.join(a.map, "loocv_points.csv"))
    lt = lo_[lo_.field == "timestamp"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    ax = axs[0]
    ax.scatter(lt.krig_deg, lt.kt, s=10, color=BLUE, alpha=0.5, edgecolor="white", linewidth=0.3, zorder=3)
    one_to_one(ax, 0, 1.3)
    ax.set_title("Ordinary kriging (production design)", fontsize=10)
    ax.set_xlabel("Predicted clear-sky index (point left out)")
    ax.set_ylabel("Held-out grid point's clear-sky index")
    txt(ax, lt.krig_deg.values, lt.kt.values, extra=f", {lt.date.nunique()} days")
    ax = axs[1]
    ax.scatter(lt.idw2, lt.kt, s=10, color=ORANGE, alpha=0.6, edgecolor="#8a5a00", linewidth=0.3, zorder=3)
    one_to_one(ax, 0, 1.3)
    ax.set_title("Inverse-distance weighting (simple comparison)", fontsize=10)
    ax.set_xlabel("Predicted clear-sky index (point left out)")
    txt(ax, lt.idw2.values, lt.kt.values, extra=f", {lt.date.nunique()} days")
    fig.suptitle("Leave-one-out cross-validation of the national map, all days pooled", fontsize=11)
    save(fig, a.out, "fig_map_loocv_scatter.png")

    # ------------------------------------------------------------------ 6. map LOOCV RMSE by day (grouped bars)
    bd = pd.read_csv(os.path.join(a.map, "loocv_by_day.csv"))
    bd = bd[bd.field == "timestamp"].reset_index(drop=True)
    x = np.arange(len(bd))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - w, bd.krig_deg_RMSE, w, color=BLUE, alpha=0.8, label="Kriging", zorder=3)
    ax.bar(x, bd.idw2_RMSE, w, color=ORANGE, alpha=0.8, label="Inverse-distance weighting", zorder=3)
    ax.bar(x + w, bd.mean_others_RMSE, w, color=GREY, alpha=0.7, label="Mean of the other points", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{pd.Timestamp(v):%d %b}\nn={int(n)}" for v, n in zip(bd.date, bd.n)], fontsize=8)
    ax.set_ylabel("Leave-one-out RMSE (clear-sky index)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.set_title("Map cross-validation error for each day", fontsize=11)
    save(fig, a.out, "fig_map_loocv_rmse_by_day.png")

    # ------------------------------------------------------------------ 7. map at the stations
    st = pd.read_csv(os.path.join(a.map, "stations_by_day.csv"))
    marks = {"ballyhaise": "o", "gurteen": "s", "johnstown_castle": "^", "malin_head": "D"}
    names = {"ballyhaise": "Ballyhaise", "gurteen": "Gurteen", "johnstown_castle": "Johnstown Castle",
             "malin_head": "Malin Head"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, col, ttl in ((axs[0], "kriged_deg", "Kriged map value at the station"),
                         (axs[1], "kt_fc_station", "Station's own forecast (no interpolation)")):
        for s, mk in marks.items():
            g = st[st.station == s]
            ax.scatter(g[col], g.kt_obs_station, s=36, marker=mk, color=BLUE, alpha=0.8, edgecolor="white",
                       linewidth=0.6, label=names[s], zorder=3)
        one_to_one(ax, 0, 1.3)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Predicted daily clear-sky index")
        txt(ax, st[col].values, st.kt_obs_station.values, extra=f" station-days, {st.date.nunique()} days")
    axs[0].set_ylabel("Observed daily clear-sky index (CMP11)")
    axs[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Daily clear-sky index at the four pyranometer stations", fontsize=11)
    save(fig, a.out, "fig_map_stations_scatter.png")


if __name__ == "__main__":
    main()
