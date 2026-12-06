#!/usr/bin/env python3
"""A16: skill against a climatological baseline, scored like smart persistence.

Usage: python3 -I a16_climatology_skill.py --paired <paired_entries.csv> --archive <forecast_archive> --evalscript <evaluate_forecasts.py>
           --a1 <a1_skill_bootstrap.py> --out <dir> --label <name> [--reps 2000] [--seed 20261205]

Baseline. For each station and calendar month, kt_clim = (PVGIS long-term mean daily horizontal irradiation, kWh/m2/day, PVGIS-SARAH3,
2005-2023, entered below) / (the mean daily clear-sky GHI of the same month in 2026 from the verification's own Ineichen-Perez clear sky at
the station, with the altitude read from the forecast files). The climatological forecast for a pair is kt_clim x the clear-sky value used for
that pair (cs_conv), exactly as smart persistence is kt_previous_day x cs_conv. Skill = 1 - RMSE_forecast / RMSE_baseline over the pairs that
have a smart-persistence baseline (the pairs of Table 5.2). Day-block bootstrap as in A1 (2,000 replicates, seed 20261205).
The PVGIS means use no 2026 data, so there is no look-ahead.
"""
import argparse, glob, importlib.util, os, re, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
for k in ("paired", "archive", "evalscript", "a1", "out", "label"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--reps", type=int, default=2000)
ap.add_argument("--seed", type=int, default=20261205)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ef = load(a.evalscript, "evaluate_forecasts")
a1 = load(a.a1, "a1_skill_bootstrap")

# PVGIS-SARAH3 monthly mean daily horizontal irradiation (H(i)_d with slope 0), kWh/m2/day, as returned by the PVGIS API
PV = {
    "ballyhaise": [0.6, 1.23, 2.29, 3.75, 4.63, 4.75, 4.45, 3.81, 2.69, 1.57, 0.82, 0.46],
    "gurteen": [0.71, 1.34, 2.43, 3.9, 4.69, 4.86, 4.54, 3.93, 2.82, 1.67, 0.92, 0.54],
    "johnstown_castle": [0.77, 1.46, 2.63, 4.22, 5.32, 5.76, 5.32, 4.42, 3.23, 1.81, 0.99, 0.63],
    "malin_head": [0.48, 1.12, 2.2, 3.8, 4.67, 4.76, 4.32, 3.63, 2.5, 1.39, 0.66, 0.35],
}

p = pd.read_csv(a.paired)
p["month"] = pd.to_datetime(p["valid_date"]).dt.month

# station altitude from the forecast files (as the verification does)
alt = {}
for site in PV:
    f = sorted(glob.glob(os.path.join(a.archive, "forecasts", "*", f"*_{site}.xml.gz")))[0]
    alt[site] = ef.parse_forecast_file(f)[1] or 0.0

kt_rows = []
ktc = {}
months = sorted(p["month"].unique())
for sid, (site, lat, lon) in ef.STATIONS.items():
    loc = ef.pvlib.location.Location(lat, lon, tz="UTC", altitude=alt[site])
    for m in months:
        start = pd.Timestamp(2026, m, 1, tz="UTC")
        end = start + pd.offsets.MonthBegin(1)
        idx = pd.date_range(start, end - pd.Timedelta(minutes=1), freq="1min")
        cs_day = float(loc.get_clearsky(idx, model="ineichen")["ghi"].sum() / 60 / 1000 / (len(idx) / 1440))
        kt = PV[site][m - 1] / cs_day
        ktc[(sid, m)] = kt
        kt_rows.append({"station": site, "month": m, "altitude_m": alt[site], "PVGIS_H_kWh_m2_day": PV[site][m - 1],
                        "clearsky_GHI_kWh_m2_day": cs_day, "kt_clim": kt})
KT = pd.DataFrame(kt_rows)
KT.to_csv(os.path.join(a.out, f"a16_kt_clim_{a.label}.csv"), index=False)
print(KT.round(3).to_string(index=False))

p["kt_clim"] = [ktc[(s, m)] for s, m in zip(p["sid"], p["month"])]
p["ghi_clim"] = p["kt_clim"] * p["cs_conv"]
q = p.dropna(subset=["ghi_base"]).copy()                 # the pairs of Table 5.2 (those with a smart-persistence baseline)
q.to_csv(os.path.join(a.out, f"a16_pairs_{a.label}.csv"), index=False)

rng = np.random.default_rng(a.seed)
order = ["[0, 12)", "[12, 24)", "[24, 36)", "[36, 48)", "[48, 72)", "[72, 96)", "[96, 120)", "[120, 144)", "[144, 168)", "[168, 240)", "[240, 241)"]


def rmse(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def row(g, model, spacing, window):
    r = {"model": model, "spacing": spacing, "window": window, "n": len(g), "days": g["valid_date"].nunique(),
         "RMSE_forecast": rmse(g.ghi_f - g.obs), "RMSE_smart_persistence": rmse(g.ghi_base - g.obs), "RMSE_climatology": rmse(g.ghi_clim - g.obs),
         "MBE_climatology": float((g.ghi_clim - g.obs).mean())}
    sp = a1.boot(g, a.reps, rng)
    cl = a1.boot(g.assign(ghi_base=g.ghi_clim), a.reps, rng)
    r.update(skill_smart=sp["skill"], skill_smart_lo=sp["lo"], skill_smart_hi=sp["hi"],
             skill_clim=cl["skill"], skill_clim_lo=cl["lo"], skill_clim_hi=cl["hi"])
    return r


rows = []
for model, g in q.groupby("model"):
    rows.append(row(g, model, "all", "pooled"))
for (model, win, lb), g in q.groupby(["model", "win_min", "lead_bin"]):
    rows.append(row(g, model, f"{win // 60} h", lb))
D = pd.DataFrame(rows)
D["o"] = D["window"].map({w: i for i, w in enumerate(["pooled"] + order)})
D = D.sort_values(["model", "o", "spacing"]).drop(columns="o")
D.to_csv(os.path.join(a.out, f"a16_climatology_skill_{a.label}.csv"), index=False)

# the two baselines against each other on the same pairs
both = {"RMSE_smart_persistence": rmse(q.ghi_base - q.obs), "RMSE_climatology": rmse(q.ghi_clim - q.obs), "n": len(q), "days": q["valid_date"].nunique()}
print("baselines on the same pairs:", {k: round(v, 2) for k, v in both.items()})

lines = ["| Model | Spacing | Lead window (h) | n | Days | RMSE forecast (W/m²) | RMSE smart persistence (W/m²) | RMSE climatology (W/m²) | Skill vs smart persistence | Skill vs climatology |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in D.iterrows():
    flag = "†" if r["days"] <= 6 else ""
    lines.append(f"| {r['model']} | {r['spacing']} | {r['window']} | {int(r['n'])} | {int(r['days'])}{flag} | {r['RMSE_forecast']:.1f} | "
                 f"{r['RMSE_smart_persistence']:.1f} | {r['RMSE_climatology']:.1f} | {r['skill_smart']:.2f} ({r['skill_smart_lo']:.2f} to {r['skill_smart_hi']:.2f}) | "
                 f"{r['skill_clim']:.2f} ({r['skill_clim_lo']:.2f} to {r['skill_clim_hi']:.2f}) |")
open(os.path.join(a.out, f"a16_table_{a.label}.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
