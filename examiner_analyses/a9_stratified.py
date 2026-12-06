#!/usr/bin/env python3
"""A9: bias and RMSE by observed clear-sky-index band, hour of day and solar-elevation band, for each station.

Usage: python3 -I a9_stratified.py --paired <paired_entries.csv> --out <dir> --tag <name>

Pairs: hourly forecasts (HARMONIE-AROME 1 h rows; ECMWF 1 h rows), preceding-interval convention, as in
paired_entries.csv. kt_o is the observed clear-sky index of the same interval. Bands: kt_o < 0.3, 0.3-0.7, > 0.7;
hour = UTC hour of the interval end; solar elevation at the interval end, 5-15, 15-25, 25-35, > 35 degrees.
Pairs from different issue runs for the same hour are kept as separate pairs, so n counts pairs, not hours.
"""
import argparse, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--paired", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tag", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
p = pd.read_csv(a.paired, parse_dates=["valid"])
p = p[p.win_min == 60].copy()
p["err"] = p.ghi_f - p.obs
p["kt_band"] = pd.cut(p.kt_o, [-np.inf, 0.3, 0.7, np.inf], labels=["<0.3", "0.3-0.7", ">0.7"], right=False)
p["elev"] = 90 - p.zen
p["elev_band"] = pd.cut(p.elev, [0, 15, 25, 35, 90], labels=["5-15", "15-25", "25-35", ">35"], right=False)
p["hour_utc"] = p.valid.dt.hour
p["hour_band"] = pd.cut(p.hour_utc, [0, 9, 11, 13, 15, 24], labels=["<=9", "10-11", "12-13", "14-15", ">=16"], right=True)
def agg(g):
    return pd.Series({"n": len(g), "days": g.valid_date.nunique(), "MBE": g.err.mean(), "RMSE": np.sqrt((g.err ** 2).mean()), "mean_obs": g.obs.mean()})
rows = []
for model, gm in p.groupby("model"):
    for sname, col in (("kt_band", "kt_band"), ("hour", "hour_band"), ("elev_band", "elev_band")):
        for st, gs in list(gm.groupby("site")) + [("all stations", gm)]:
            r = gs.groupby(col, observed=True).apply(agg, include_groups=False).reset_index().rename(columns={col: "band"})
            r.insert(0, "stratum", sname); r.insert(0, "station", st); r.insert(0, "model", model); rows.append(r)
R = pd.concat(rows); R.to_csv(os.path.join(a.out, f"a9_stratified_{a.tag}.csv"), index=False)
for model in ("harmonie", "ecmwf"):
    for sname in ("kt_band", "hour", "elev_band"):
        t = R[(R.model == model) & (R.stratum == sname)]
        print(f"\n== {a.tag} {model} {sname}: RMSE (MBE) [n]")
        pv = t.assign(v=t.apply(lambda r: f"{r.RMSE:5.1f} ({r.MBE:+5.1f}) [{int(r.n)}]", axis=1)).pivot(index="station", columns="band", values="v")
        print(pv.to_string())
# share of squared error by band, all stations
for model in ("harmonie",):
    g = p[p.model == model]; tot = (g.err ** 2).sum()
    print("\nshare of squared error by kt band:", (g.groupby("kt_band", observed=True).err.apply(lambda e: (e ** 2).sum()) / tot).round(3).to_dict(),
          "share of pairs:", (g.kt_band.value_counts(normalize=True)).round(3).to_dict())
