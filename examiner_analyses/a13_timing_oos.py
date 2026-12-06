#!/usr/bin/env python3
"""Timing test on the out-of-sample days (second half of A13): Table 5.1 and Figure 5.3 repeated on 18 Oct-5 Dec 2026.
Usage: python3 -I a13_timing_oos.py --verif <out-of-sample verification dir (alignment_test.csv, alignment_by_model_spacing.csv, lag_scan.csv)> --out <dir>
Figure style as make_plots.py (steelblue/orange, light grid, 6.5 x 3.1 inch (A4 text width, labels 9 pt)), saved at 300 dpi on a white background."""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--verif", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
BLUE, ORANGE, GREY, INK = "steelblue", "orange", "#8a8a8a", "#222222"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- Table 5.1: four conventions, hourly HARMONIE-AROME
t = pd.read_csv(os.path.join(a.verif, "alignment_test.csv")).set_index("convention").loc[["preceding", "centred", "following", "instantaneous"]]
names = {"preceding": "Preceding hour", "centred": "Centred", "following": "Following", "instantaneous": "Instantaneous"}
L = ["| Convention | MBE (W/m²) | MAE (W/m²) | RMSE (W/m²) | nRMSE (%) | Correlation |", "|---|---|---|---|---|---|"]
for k, r in t.iterrows():
    L.append(f"| {names[k]} | {r.MBE:+.1f} | {r.MAE:.1f} | {r.RMSE:.1f} | {r['nRMSE_%']:.1f} | {r['corr']:.3f} |")
n = int(t.n.iloc[0])
b = pd.read_csv(os.path.join(a.verif, "alignment_by_model_spacing.csv"))
M = ["| Model | Spacing | n | Preceding RMSE (W/m²) | Centred RMSE (W/m²) | Following RMSE (W/m²) | Instantaneous RMSE (W/m²) |", "|---|---|---|---|---|---|---|"]
for (model, sp), g in b.groupby(["model", "spacing_min"]):
    g = g.set_index("convention")
    M.append(f"| {'HARMONIE-AROME' if model == 'harmonie' else 'ECMWF'} | {sp // 60} h | {int(g.n.iloc[0])} | " + " | ".join(f"{g.loc[c, 'RMSE']:.1f}" for c in ["preceding", "centred", "following", "instantaneous"]) + " |")
M = [M[0], M[1]] + sorted(M[2:], key=lambda s: (s.split("|")[1].strip() != "HARMONIE-AROME", int(s.split("|")[2].strip().split()[0])))
open(os.path.join(a.out, "a13_table_5_1_out_of_sample.md"), "w").write(
    f"**Table 5.1 (out-of-sample, forecasts issued 18 Oct-5 Dec 2026). Hourly HARMONIE-AROME against the four observation-window conventions, n = {n}**\n\n" + "\n".join(L) +
    "\n\n**Same test by model and spacing**\n\n" + "\n".join(M) + "\n")
print("\n".join(L)); print(); print("\n".join(M))

# ---- Figure 5.3: lag scan
ls = pd.read_csv(os.path.join(a.verif, "lag_scan.csv"))
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.1))
ax = axs[0]
ax.plot(ls.lag_min, ls.RMSE, color=ORANGE, lw=1.4, marker="o", ms=3, zorder=3)
i = ls.RMSE.idxmin()
ax.scatter([ls.lag_min[i]], [ls.RMSE[i]], s=40, color="white", edgecolor=INK, zorder=4)
ax.annotate(f"minimum\n{ls.RMSE[i]:.1f} W/m$^2$ at {int(ls.lag_min[i])} min", (ls.lag_min[i], ls.RMSE[i]), xytext=(0.5, 0.78),
            textcoords="axes fraction", ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_xlabel("Window shift (min)"); ax.set_ylabel("RMSE (W/m$^2$)"); ax.grid(True, alpha=0.3)
ax = axs[1]
ax.plot(ls.lag_min, ls["corr"], color=BLUE, lw=1.4, marker="o", ms=3, zorder=3)
j = ls["corr"].idxmax()
ax.scatter([ls.lag_min[j]], [ls["corr"][j]], s=40, color="white", edgecolor=INK, zorder=4)
ax.set_xlabel("Window shift (min)"); ax.set_ylabel("Correlation"); ax.grid(True, alpha=0.3)
fig.suptitle("Timing test, 18 Oct to 5 Dec: hourly HARMONIE-AROME, 60-min window " f"(n = {int(ls.n.iloc[0])})", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_5_3_lag_scan_out_of_sample.png"), dpi=300, facecolor="white"); plt.close(fig)
print("lag at RMSE minimum:", int(ls.lag_min[i]), "RMSE", round(ls.RMSE[i], 1), "| lag at correlation maximum:", int(ls.lag_min[j]), round(ls['corr'][j], 3))
print(ls[ls.lag_min.isin([-120, -15, 0, 15, 120])][["lag_min", "RMSE", "corr"]].round(2).to_string(index=False))
