#!/usr/bin/env python3
"""A12: one-at-a-time sensitivity of daily DC energy (Galway, 4 kWp, tilt 35, south) to the model-chain settings.

Usage: python3 -I a12_sensitivity.py --archive <forecast_archive> --main <main.py as deployed>
           --evalscript <evaluate_forecasts.py> --a10inputs <a10_mean_day_inputs.csv> --out <dir>

Example days: station-days (6-31 Oct 2026, four stations, complete 24 h of preceding-hour CMP11 means) with the
highest, median and lowest ratio of observed daily GHI to the Ineichen-Perez clear-sky daily GHI. Irradiance is run
through the deployed chain (main.py, 10-minute sub-steps, Erbs, isotropic transposition, Ayompe cell temperature).
Ambient temperature and wind: mean October values by UTC hour (a10_mean_day_inputs.csv). One setting changes at a time.
"""
import argparse, importlib.util, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("archive", "main", "evalscript", "a10inputs", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--cap", type=float, default=None)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
ef = load(a.evalscript, "evaluate_forecasts"); app = load(a.main, "main"); pvlib = app.pvlib

if a.cap is not None:
    app.MAX_WINDOW_KT = a.cap
LAT, LON, TILT, AZ, KWP = 53.2707, -9.0568, 35, 180, 4.0
inp = pd.read_csv(a.a10inputs).set_index("hour_end_utc"); Tm, Wm = inp["T_C"], inp["wind_ms"]
BASE = dict(pr=0.86, gamma=-0.004, albedo=0.25, model="isotropic", dtl=0.0)
orig_transpose = app._transpose; orig_gamma = app.TEMP_COEFF_PER_C

class Loc(pvlib.location.Location):
    dtl = 0.0
    def get_clearsky(self, times, model="ineichen", **kw):
        if model == "ineichen":
            tl = pvlib.clearsky.lookup_linke_turbidity(times, self.latitude, self.longitude).values + self.dtl
            kw["linke_turbidity"] = pd.Series(tl, index=times)
        return super().get_clearsky(times, model=model, **kw)

def run_day(day, ghi_by_hour, cfg):
    loc = Loc(LAT, LON, tz="UTC", altitude=0); loc.dtl = cfg["dtl"]
    def transpose(ghi, zenith, azimuth, times, tilt, saz):
        dd = pvlib.irradiance.erbs(ghi, zenith, times)
        kw = dict(surface_tilt=tilt, surface_azimuth=saz, solar_zenith=zenith, solar_azimuth=azimuth,
                  dni=dd["dni"].fillna(0), ghi=ghi, dhi=dd["dhi"].fillna(0), albedo=cfg["albedo"])
        if cfg["model"] == "perez":
            kw["model"] = "perez"; kw["dni_extra"] = pvlib.irradiance.get_extra_radiation(times)
            kw["airmass"] = pvlib.atmosphere.get_relative_airmass(zenith)
        return pvlib.irradiance.get_total_irradiance(**kw)["poa_global"]
    app._transpose = transpose; app.TEMP_COEFF_PER_C = cfg["gamma"]
    try:
        ends = pd.date_range(pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=1), periods=24, freq="1h")
        df = pd.DataFrame({"datetime": ends, "globalRadiation": [float(ghi_by_hour.get(t.hour, 0.0)) for t in ends],
                           "temperature": [Tm.get(t.hour, np.nan) for t in ends], "windSpeed": [Wm.get(t.hour, np.nan) for t in ends],
                           "interval_hours": 1.0})
        df["temperature"] = df["temperature"].interpolate().bfill().ffill(); df["windSpeed"] = df["windSpeed"].interpolate().bfill().ffill()
        out = app._power_preceding(df, loc, TILT, AZ, KWP, cfg["pr"])
        return float(out["dc_power_w"].sum() / 1000), float(out["poa_wm2"].sum() / 1000)
    finally:
        app._transpose = orig_transpose; app.TEMP_COEFF_PER_C = orig_gamma

# ---- observed station-days
obs = ef.load_observations(os.path.join(a.archive, "observations")); qual = []
series = ef.clean_observations(obs, qual); fr = []
for sid, d in series.items():
    r = d["cmp11"].rolling(60, min_periods=54).mean(); hr = r[(r.index.minute == 0)]
    hr = hr[(hr.index > "2026-10-06 00:00") & (hr.index <= "2026-11-01 00:00")]
    fr.append(pd.DataFrame({"sid": sid, "end": hr.index, "ghi": hr.values}))
H = pd.concat(fr).dropna()
e1 = H.end - pd.Timedelta(minutes=1)
if e1.dt.tz is not None:
    e1 = e1.dt.tz_convert("UTC").dt.tz_localize(None)
H["day"] = e1.dt.normalize(); H["h"] = H.end.dt.hour

loc0 = Loc(LAT, LON, tz="UTC", altitude=0)
def cs_daily(day):
    t = pd.date_range(pd.Timestamp(day, tz="UTC"), periods=24 * 60, freq="1min")
    return float(loc0.get_clearsky(t, model="ineichen")["ghi"].sum() / 60 / 1000)
rows = []
for (sid, day), g in H.groupby(["sid", "day"]):
    if g.h.nunique() < 24: continue
    rows.append((sid, day, g.ghi.sum() / 1000, cs_daily(day)))
SD = pd.DataFrame(rows, columns=["sid", "day", "ghi_kwh_m2", "cs_kwh_m2"]); SD["kt_daily"] = SD.ghi_kwh_m2 / SD.cs_kwh_m2
SD = SD.sort_values("kt_daily").reset_index(drop=True)
pick = {"overcast (lowest daily clearness)": SD.iloc[0], "median day": SD.iloc[len(SD) // 2], "clear (highest daily clearness)": SD.iloc[-1]}
days_tab = pd.DataFrame([{"example": k, "station": v.sid, "date": str(v.day.date()), "GHI_kWh_m2_day": v.ghi_kwh_m2,
                          "clear_sky_GHI_kWh_m2_day": v.cs_kwh_m2, "daily_clearness": v.kt_daily} for k, v in pick.items()])
days_tab.to_csv(os.path.join(a.out, "a12_example_days.csv"), index=False)
print(days_tab.round(3).to_string(index=False)); print("station-days available:", len(SD))

cases = [("baseline", BASE),
         ("performance ratio 0.81", {**BASE, "pr": 0.81}), ("performance ratio 0.91", {**BASE, "pr": 0.91}),
         ("temperature coefficient -0.003 /degC", {**BASE, "gamma": -0.003}), ("temperature coefficient -0.005 /degC", {**BASE, "gamma": -0.005}),
         ("transposition: Perez (allsitescomposite1990)", {**BASE, "model": "perez"}),
         ("albedo 0.10", {**BASE, "albedo": 0.10}), ("albedo 0.30", {**BASE, "albedo": 0.30}),
         ("Linke turbidity -1", {**BASE, "dtl": -1.0}), ("Linke turbidity +1", {**BASE, "dtl": 1.0})]
res = []
for ex, v in pick.items():
    ghi = H[(H.sid == v.sid) & (H.day == v.day)].set_index("h")["ghi"]
    base = run_day(v.day, ghi, BASE)
    for name, cfg in cases:
        E, P = run_day(v.day, ghi, cfg)
        res.append((ex, name, E, P, E - base[0], 100 * (E - base[0]) / base[0]))
R = pd.DataFrame(res, columns=["example_day", "setting", "DC_energy_kWh_day", "POA_kWh_m2_day", "difference_kWh_day", "difference_pct"])
R.to_csv(os.path.join(a.out, "a12_sensitivity_long.csv"), index=False)
print(R.round(3).to_string(index=False))
# wide table: energy and % by day
w = R.pivot(index="setting", columns="example_day", values="DC_energy_kWh_day").reindex([c[0] for c in cases])
wp = R.pivot(index="setting", columns="example_day", values="difference_pct").reindex([c[0] for c in cases])
cols = list(pick.keys())
lines = ["| Setting (one change at a time) | " + " | ".join(f"{c}: kWh/day (change %)" for c in cols) + " |", "|---|" + "---|" * len(cols)]
for s in w.index:
    cells = []
    for c in cols:
        cells.append(f"{w.loc[s, c]:.2f}" + ("" if s == "baseline" else f" ({wp.loc[s, c]:+.1f})"))
    lines.append(f"| {s} | " + " | ".join(cells) + " |")
open(os.path.join(a.out, "a12_sensitivity_table.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
