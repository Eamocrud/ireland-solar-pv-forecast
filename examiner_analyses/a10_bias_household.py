#!/usr/bin/env python3
"""A10: the HARMONIE-AROME hourly bias (-18.5 W/m2, -9 %) expressed as household DC energy.

Usage: python3 -I a10_bias_household.py --archive <forecast_archive> --paired <paired_entries.csv>
           --main <main.py as deployed> --evalscript <evaluate_forecasts.py> --out <dir>

Method. Mean observed October day: the preceding-hour mean CMP11 irradiance at each UTC hour, averaged over
the four stations and the 12 days 6-17 Oct (observations only). Temperature and wind: mean of the HARMONIE
forecast values by hour of day over the same sites and days (there are no measured temperatures).
Chain: the deployed functions in main.py (10-min sub-steps, Ineichen-Perez, Erbs, isotropic transposition,
Ayompe cell temperature, gamma -0.004/C, PR 0.86), 4 kWp, tilt 35, azimuth 180, Galway, altitude 0, run for
12 Oct geometry. The biased day is the same day with the irradiance changed by the bias, two ways:
(i) multiplicative, x(1 - nMBE); (ii) additive, -18.5 W/m2 in every hour with observed irradiance > 0 (floor 0).
"""
import argparse, glob, gzip, importlib.util, os, sys
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("archive", "paired", "main", "evalscript", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
ef = load(a.evalscript, "evaluate_forecasts"); app = load(a.main, "main")

# ---- bias from the verification pairs (HARMONIE hourly, preceding)
p = pd.read_csv(a.paired); h = p[(p.model == "harmonie") & (p.win_min == 60)]
mbe = float((h.ghi_f - h.obs).mean()); mean_obs = float(h.obs.mean()); nmbe = mbe / mean_obs
print(f"HARMONIE hourly pairs n={len(h)}: MBE {mbe:.2f} W/m2, mean obs {mean_obs:.1f}, nMBE {100*nmbe:.2f} %")

# ---- mean observed day
obs = ef.load_observations(os.path.join(a.archive, "observations")); qual = []
series = ef.clean_observations(obs, qual)
frames = []
for sid, df in series.items():
    r = df["cmp11"].rolling(60, min_periods=54).mean()
    hr = r[(r.index.minute == 0)]
    hr = hr[(hr.index > "2026-10-06 00:00") & (hr.index <= "2026-10-18 00:00")]
    frames.append(pd.DataFrame({"sid": sid, "end": hr.index, "ghi": hr.values}))
H = pd.concat(frames).dropna()
H["h"] = H.end.dt.hour
mo = H.groupby("h").ghi.mean()
print("observed hourly values used: n =", len(H))

# ---- mean forecast temperature and wind by hour (HARMONIE entries, 4 stations, 6-17 Oct)
rec = []
for f in sorted(glob.glob(os.path.join(a.archive, "forecasts", "2026-10-*", "*.xml.gz"))):
    site = os.path.basename(f).split("Z_")[1][:-7]
    if site not in ("ballyhaise", "gurteen", "johnstown_castle", "malin_head"):
        continue
    root = ET.fromstring(gzip.open(f, "rt", encoding="utf-8").read())
    hto = [pd.Timestamp(m.attrib["to"]) for m in root.iter("model") if m.attrib["name"] == "harmonie"][0]
    for te in root.iter("time"):
        if te.attrib["from"] != te.attrib["to"]:
            continue
        t = pd.Timestamp(te.attrib["from"])
        if t > hto or not (pd.Timestamp("2026-10-06", tz="UTC") < t <= pd.Timestamp("2026-10-18", tz="UTC")):
            continue
        loc = te.find("location"); T = loc.find("temperature"); W = loc.find("windSpeed")
        if T is not None and W is not None:
            rec.append((t.hour, float(T.attrib["value"]), float(W.attrib["mps"])))
R = pd.DataFrame(rec, columns=["h", "T", "W"]).groupby("h").mean()
print("temperature/wind entries used:", len(rec))

def run(ghi):
    end = pd.date_range("2026-10-12 01:00", periods=24, freq="1h", tz="UTC")
    df = pd.DataFrame({"datetime": end, "globalRadiation": [float(ghi.get(t.hour, 0.0)) for t in end],
                       "temperature": [R["T"].get(t.hour, np.nan) for t in end],
                       "windSpeed": [R["W"].get(t.hour, np.nan) for t in end], "interval_hours": 1.0})
    df["temperature"] = df["temperature"].interpolate().bfill().ffill(); df["windSpeed"] = df["windSpeed"].interpolate().bfill().ffill()
    loc = app.pvlib.location.Location(53.2707, -9.0568, tz="UTC", altitude=0)
    out = app._power_preceding(df, loc, 35, 180, 4.0, 0.86)
    return float((out["dc_power_w"] * 1.0 / 1000).sum()), df, out   # kWh (1-h intervals)

E0, df0, o0 = run(mo)
mult = mo * (1 + nmbe)
E1, _, _ = run(mult)
add = pd.Series({k: (max(v + mbe, 0.0) if v > 0 else 0.0) for k, v in mo.items()})
E2, _, _ = run(add)
rows = [
    ("observed mean October day", mo.sum() / 1000, E0, np.nan, np.nan),
    (f"HARMONIE-like: GHI x {1+nmbe:.3f} (nMBE {100*nmbe:.1f} %)", mult.sum() / 1000, E1, E1 - E0, 100 * (E1 - E0) / E0),
    (f"HARMONIE-like: GHI {mbe:+.1f} W/m2 in daylight hours", add.sum() / 1000, E2, E2 - E0, 100 * (E2 - E0) / E0),
]
res = pd.DataFrame(rows, columns=["case", "daily_GHI_kWh_m2", "DC_energy_kWh_day_4kWp", "difference_kWh_day", "difference_pct"])
os.makedirs(a.out, exist_ok=True)
res.to_csv(os.path.join(a.out, "a10_bias_household.csv"), index=False)
pd.DataFrame({"hour_end_utc": mo.index, "obs_ghi_Wm2": mo.values, "T_C": R["T"].reindex(mo.index).values,
              "wind_ms": R["W"].reindex(mo.index).values}).to_csv(os.path.join(a.out, "a10_mean_day_inputs.csv"), index=False)
print(res.round(3).to_string(index=False))
