#!/usr/bin/env python3
"""A15: provisional spread of the daily-energy error by lead window, from the GHI verification archive.

Usage: python3 -I a15_daily_energy_error.py --archive <forecast_archive> --main <main.py as deployed>
           --evalscript <evaluate_forecasts.py> --a10inputs <a10_mean_day_inputs.csv> --out <dir> --label <name>
           [--first-issue YYYY-MM-DD] [--last-issue YYYY-MM-DD]

Method. For each forecast file of the four pyranometer stations and each UTC day that the file covers completely
(rows at 00:00 and 24:00 UTC with no gap above 6 h; a day on which the model changes is kept and labelled by the model of the row nearest 12:00 UTC), the forecast irradiance rows are run through
the deployed chain (main.py: preceding-interval convention, 10-minute sub-steps, Ineichen-Perez, Erbs, isotropic transposition,
Ayompe cell temperature) for a 4 kWp array, tilt 35, azimuth 180, PR 0.86, altitude 0 m, at the station's coordinates.
The reference is the same chain driven by the observed one-hour CMP11 means of that station and day (days with all 24 hours).
Ambient temperature and wind are the same mean-by-hour values (a10_mean_day_inputs.csv) in both runs, so the difference is due
to irradiance only. Error = forecast energy - observed-driven energy, kWh per day. Lead of a day = hours from the model run
(termin) of the row nearest 12:00 UTC to 12:00 UTC of that day. The household power was never measured: these are provisional energy equivalents.
"""
import argparse
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
for k in ("archive", "main", "evalscript", "a10inputs", "out", "label"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--first-issue", default=None)
ap.add_argument("--last-issue", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ef = load(a.evalscript, "evaluate_forecasts")
app = load(a.main, "main")
KWP, TILT, AZ, PR = 4.0, 35, 180, 0.86
inp = pd.read_csv(a.a10inputs).set_index("hour_end_utc")
Tm, Wm = inp["T_C"], inp["wind_ms"]
EDGES = [0, 12, 24, 36, 48, 72, 96, 120, 144, 168, 240, 241]


def chain(df, loc):
    """Run the deployed chain; df has datetime (UTC, row end), globalRadiation, interval_hours. Returns the mean power per row (W)."""
    df = df.copy()
    h = pd.DatetimeIndex(df["datetime"]).hour
    df["temperature"] = [Tm.get(x, np.nan) for x in h]
    df["windSpeed"] = [Wm.get(x, np.nan) for x in h]
    df["temperature"] = df["temperature"].interpolate().bfill().ffill()
    df["windSpeed"] = df["windSpeed"].interpolate().bfill().ffill()
    out = app._power_preceding(df, loc, TILT, AZ, KWP, PR)
    return out["dc_power_w"].to_numpy()


# ------------------------------------------------------------------ observed-driven reference energy
obs = ef.load_observations(os.path.join(a.archive, "observations"))
qual = []
series = ef.clean_observations(obs, qual)
locs = {sid: app.pvlib.location.Location(lat, lon, tz="UTC", altitude=0.0) for sid, (n, lat, lon) in ef.STATIONS.items()}
E_obs = {}
for sid, d in series.items():
    if sid not in ef.STATIONS:
        continue
    r = d["cmp11"].rolling(60, min_periods=54).mean()
    hr = r[r.index.minute == 0].dropna()
    idx = hr.index.tz_localize("UTC") if hr.index.tz is None else hr.index.tz_convert("UTC")
    hr = pd.Series(hr.values, index=idx)
    days = sorted({(t - pd.Timedelta(minutes=1)).normalize() for t in hr.index})
    for day in days:
        ends = pd.date_range(day + pd.Timedelta(hours=1), periods=24, freq="1h")
        if not all(t in hr.index for t in ends):
            continue
        df = pd.DataFrame({"datetime": ends, "globalRadiation": [float(hr[t]) for t in ends], "interval_hours": 1.0})
        E_obs[(sid, day.tz_localize(None))] = float(chain(df, locs[sid]).sum() / 1000)
print(f"observed reference station-days: {len(E_obs)}")

# ------------------------------------------------------------------ forecast-driven energy for each complete day
rows = []
n_files = n_days_all = n_mixed = n_incomplete = n_noobs = 0
for path in sorted(glob.glob(os.path.join(a.archive, "forecasts", "*", "*.xml.gz"))):
    folder = os.path.basename(os.path.dirname(path))
    if (a.first_issue and folder < a.first_issue) or (a.last_issue and folder > a.last_issue):
        continue
    site = re.match(r"\d{4}Z_(.+)\.xml\.gz", os.path.basename(path)).group(1)
    if site not in ef.NAME2ID:
        continue
    sid = ef.NAME2ID[site]
    f, _ = ef.parse_forecast_file(path)
    n_files += 1
    f = f.sort_values("valid").reset_index(drop=True)
    for day in sorted({v.normalize() for v in f["valid"]}):
        n_days_all += 1
        sub = f[(f["valid"] >= day) & (f["valid"] <= day + pd.Timedelta(days=1))]
        if len(sub) < 2 or sub["valid"].iloc[0] != day or sub["valid"].iloc[-1] != day + pd.Timedelta(days=1):
            n_incomplete += 1
            continue
        gaps = sub["valid"].diff().dt.total_seconds().iloc[1:] / 3600.0
        if gaps.max() > app.MAX_INTERVAL_HOURS + 1e-9:
            n_incomplete += 1
            continue
        win = sub.iloc[1:]
        if (win["model"] == "unknown").any():
            n_incomplete += 1
            continue
        switched = win["model"].nunique() > 1
        n_mixed += int(switched)
        if (sid, day) not in E_obs:
            n_noobs += 1
            continue
        df = pd.DataFrame({"datetime": pd.DatetimeIndex(win["valid"]).tz_localize("UTC"), "globalRadiation": win["ghi_f"].to_numpy(),
                           "interval_hours": gaps.to_numpy()})
        p = chain(df, locs[sid])
        Ef = float((p * gaps.to_numpy()).sum() / 1000)
        k = int(np.argmin(np.abs((win["valid"] - (day + pd.Timedelta(hours=12))).dt.total_seconds().to_numpy())))
        noon = win.iloc[k]; noon_gap = float(gaps.to_numpy()[k])
        termin = noon["termin"]
        lead = (day + pd.Timedelta(hours=12) - termin).total_seconds() / 3600.0
        rows.append({"file": os.path.relpath(path, os.path.join(a.archive, "forecasts")), "sid": sid, "valid_date": day.date(),
                     "model": noon["model"], "spacing_h": noon_gap, "model_switch_in_day": bool(switched), "lead_noon_h": lead,
                     "E_forecast_kWh": Ef, "E_observed_chain_kWh": E_obs[(sid, day)]})
R = pd.DataFrame(rows)
R["error_kWh"] = R["E_forecast_kWh"] - R["E_observed_chain_kWh"]
R["lead_bin"] = pd.cut(R["lead_noon_h"], EDGES, right=False).astype(str)
R.to_csv(os.path.join(a.out, f"a15_daily_energy_errors_{a.label}.csv"), index=False)
print(f"files {n_files}; file-days seen {n_days_all}; incomplete {n_incomplete}; days with a model switch (kept) {n_mixed}; no observed day {n_noobs}; used {len(R)}")

# ------------------------------------------------------------------ summary by model, spacing and lead window
def q(x, p):
    return float(np.quantile(x, p))

lab = {1.0: "1 h", 3.0: "3 h", 6.0: "6 h"}
rec = []
for (model, sp, lb), g in R.groupby(["model", "spacing_h", "lead_bin"]):
    e = g["error_kWh"].to_numpy()
    rec.append({"model": model, "spacing": lab.get(sp, f"{sp:g} h"), "lead_bin": lb, "station_days": len(g), "days": g["valid_date"].nunique(), "days_with_model_switch": int(g["model_switch_in_day"].sum()),
                "mean_observed_kWh_day": float(g["E_observed_chain_kWh"].mean()), "bias_kWh_day": float(e.mean()),
                "MAE_kWh_day": float(np.abs(e).mean()), "RMSE_kWh_day": float(np.sqrt((e ** 2).mean())),
                "q05": q(e, 0.05), "q25": q(e, 0.25), "q50": q(e, 0.50), "q75": q(e, 0.75), "q95": q(e, 0.95)})
S = pd.DataFrame(rec)
order = {b: i for i, b in enumerate(pd.cut([0.5, 12, 24, 36, 48, 72, 96, 120, 144, 168, 240], EDGES, right=False).astype(str))}
S["o"] = S["lead_bin"].map(order)
S = S.sort_values(["model", "spacing", "o"]).drop(columns="o")
S.to_csv(os.path.join(a.out, f"a15_quantiles_{a.label}.csv"), index=False)

pooled = R["error_kWh"].to_numpy()
print("pooled: n %d, days %d, bias %.2f, MAE %.2f, RMSE %.2f, quantiles 5/25/50/75/95: %s" % (
    len(R), R["valid_date"].nunique(), pooled.mean(), np.abs(pooled).mean(), np.sqrt((pooled ** 2).mean()),
    np.round(np.quantile(pooled, [0.05, 0.25, 0.5, 0.75, 0.95]), 2)))
print("mean observed-chain daily energy: %.2f kWh" % R["E_observed_chain_kWh"].mean())

lines = ["| Model at midday (spacing) | Lead window (h) | Days | Station-days | Mean observed-driven energy (kWh/day) | Bias (kWh/day) | MAE (kWh/day) | MAE (% of mean) | 5 % (kWh/day) | 25 % (kWh/day) | Median (kWh/day) | 75 % (kWh/day) | 95 % (kWh/day) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in S.iterrows():
    flag = "†" if r["days"] <= 6 else ""
    lines.append(f"| {r['model']} ({r['spacing']}) | {r['lead_bin']} | {int(r['days'])}{flag} | {int(r['station_days'])} | {r['mean_observed_kWh_day']:.1f} | "
                 f"{r['bias_kWh_day']:+.2f} | {r['MAE_kWh_day']:.2f} | {100 * r['MAE_kWh_day'] / r['mean_observed_kWh_day']:.0f} | {r['q05']:+.2f} | {r['q25']:+.2f} | {r['q50']:+.2f} | {r['q75']:+.2f} | {r['q95']:+.2f} |")
open(os.path.join(a.out, f"a15_table_{a.label}.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
