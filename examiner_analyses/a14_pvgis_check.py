#!/usr/bin/env python3
"""A14: plausibility check of the app's Galway 4 kWp output against PVGIS (October).

Usage: python3 -I a14_pvgis_check.py --archive <forecast_archive> --main <main.py as deployed>
           --evalscript <evaluate_forecasts.py> --a10inputs <a10_mean_day_inputs.csv> --out <dir>

PVGIS values (as returned by the PVGIS v5.3 API, PVGIS-SARAH3, 2005-2023, elevation 5 m, horizon on,
4 kWp c-Si, 14 % system loss, slope 35, azimuth 0 = south) are held in PVGIS below and written to pvgis_inputs.csv.
App: deployed functions of main.py (Ineichen-Perez clear sky with the pvlib Linke climatology, Erbs, isotropic
transposition, albedo 0.25 pvlib default, Ayompe cell temperature, gamma -0.004/C, PR 0.86), altitude 0 m, no horizon.
"""
import argparse, glob, gzip, importlib.util, os, sys
import xml.etree.ElementTree as ET
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("archive", "main", "evalscript", "a10inputs", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
ef = load(a.evalscript, "evaluate_forecasts"); app = load(a.main, "main")

LAT, LON, TILT, AZ, KWP, PR = 53.2707, -9.0568, 35, 180, 4.0, 0.86
PVGIS_E_D, PVGIS_HI_D, PVGIS_E_M = 7.68, 2.33, 238.17
PVGIS_GCS = [0,0,0,0,0,0,0,133.03,339.91,532.22,673.22,744.44,738.04,654.69,503.75,305.83,98.16,0,0,0,0,0,0,0]
pd.DataFrame({"hour_utc": range(24), "Gcs_i_Wm2": PVGIS_GCS}).to_csv(os.path.join(a.out, "pvgis_inputs_clearsky_profile.csv"), index=False)
pd.DataFrame([{"month": 10, "E_d_kWh_day": PVGIS_E_D, "Hi_d_kWh_m2_day": PVGIS_HI_D, "E_m_kWh_month": PVGIS_E_M,
               "radiation_db": "PVGIS-SARAH3", "years": "2005-2023", "elevation_m": 5, "horizon": "DEM-calculated"}]).to_csv(
    os.path.join(a.out, "pvgis_inputs_october_monthly.csv"), index=False)

loc = app.pvlib.location.Location(LAT, LON, tz="UTC", altitude=0)
inp = pd.read_csv(a.a10inputs).set_index("hour_end_utc")      # mean October T and wind by UTC hour (6-17 Oct)
Tmean = inp["T_C"]; Wmean = inp["wind_ms"]

def chain_day(day, ghi_by_end_hour=None, T=None, W=None):
    """Run the deployed chain for one UTC day with hourly mean GHI (preceding convention). Returns (kWh DC, kWh/m2 POA)."""
    ends = pd.date_range(pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=1), periods=24, freq="1h")
    if ghi_by_end_hour is None:                                  # clear-sky GHI: hourly mean of 10-min sub-steps
        g = []
        for t in ends:
            mids = t - pd.Timedelta(minutes=60) + pd.Timedelta(minutes=10) * np.arange(6) + pd.Timedelta(minutes=5)
            g.append(float(loc.get_clearsky(pd.DatetimeIndex(mids), model="ineichen")["ghi"].mean()))
    else:
        g = [float(ghi_by_end_hour.get(t.hour, 0.0)) for t in ends]
    Ts = T if T is not None else Tmean; Ws = W if W is not None else Wmean
    df = pd.DataFrame({"datetime": ends, "globalRadiation": g,
                       "temperature": [Ts.get(t.hour, np.nan) for t in ends],
                       "windSpeed": [Ws.get(t.hour, np.nan) for t in ends], "interval_hours": 1.0})
    df["temperature"] = df["temperature"].interpolate().bfill().ffill(); df["windSpeed"] = df["windSpeed"].interpolate().bfill().ffill()
    out = app._power_preceding(df, loc, TILT, AZ, KWP, PR)
    return float(out["dc_power_w"].sum() / 1000), float(out["poa_wm2"].sum() / 1000), float(sum(g) / 1000), out

# ---------- (1) clear sky: app vs PVGIS Gcs(i)
days = pd.date_range("2026-10-01", "2026-10-31", freq="D")
cs = [chain_day(d) for d in days]
E_cs = np.array([c[0] for c in cs]); H_cs = np.array([c[1] for c in cs]); G_cs = np.array([c[2] for c in cs])
pv_cs_daily = sum(PVGIS_GCS) / 1000.0
rows = [("PVGIS clear-sky day (Gcs(i), hourly sum)", np.nan, pv_cs_daily, np.nan)]
for lab, idx in (("app clear-sky, mean of 1-31 Oct", slice(None)), ("app clear-sky, 15 Oct", [14]), ("app clear-sky, 12 Oct", [11])):
    rows.append((lab, float(np.mean(G_cs[idx])), float(np.mean(H_cs[idx])), float(np.mean(E_cs[idx]))))
cs_tab = pd.DataFrame(rows, columns=["case", "GHI_kWh_m2_day", "POA_kWh_m2_day", "DC_energy_kWh_day_4kWp"])
ratio_pv = PVGIS_E_D / PVGIS_HI_D
cs_tab.loc[0, "DC_energy_kWh_day_4kWp"] = np.nan
print(cs_tab.round(3).to_string(index=False))

# hourly clear-sky POA profile, mean over October: app interval-mean (interval starting at hh:00) vs PVGIS
prof = np.zeros(24); prof_inst = np.zeros(24)
for d in days:
    _, _, _, o = chain_day(d)
    p = o.set_index(o["datetime"].dt.tz_convert("UTC"))["poa_wm2"]
    for h in range(24):
        t = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=h, minutes=30)
        prof[h] += p.get(t, 0.0) / len(days)
    ti = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=h) for h in range(24)])
    sp = loc.get_solarposition(ti); gh = loc.get_clearsky(ti, model="ineichen")["ghi"]
    pi = app._transpose(gh, sp["zenith"], sp["azimuth"], ti, TILT, AZ).clip(lower=0).fillna(0).values
    prof_inst += pi / len(days)
profdf = pd.DataFrame({"hour_utc": range(24), "PVGIS_Gcs_i_Wm2": PVGIS_GCS, "app_POA_interval_mean_hh00_to_hh59_Wm2": prof,
                       "app_POA_instant_at_hh00_Wm2": prof_inst})
profdf.to_csv(os.path.join(a.out, "a14_clearsky_profile.csv"), index=False)
print("peak PVGIS %.0f W/m2 at %02d UTC; app interval-mean peak %.0f at %02d; app instant peak %.0f at %02d" % (
    max(PVGIS_GCS), int(np.argmax(PVGIS_GCS)), prof.max(), int(np.argmax(prof)), prof_inst.max(), int(np.argmax(prof_inst))))
print("daily totals kWh/m2: PVGIS %.3f, app interval-mean %.3f, app instant %.3f" % (pv_cs_daily, prof.sum()/1000, prof_inst.sum()/1000))

# ---------- (2) all-sky October from observations (four stations; mean over days)
obs = ef.load_observations(os.path.join(a.archive, "observations")); qual = []
series = ef.clean_observations(obs, qual)
fr = []
for sid, df in series.items():
    r = df["cmp11"].rolling(60, min_periods=54).mean()
    hr = r[(r.index.minute == 0)]
    hr = hr[(hr.index > "2026-10-06 00:00") & (hr.index <= "2026-11-01 00:00")]
    fr.append(pd.DataFrame({"sid": sid, "end": hr.index, "ghi": hr.values}))
H = pd.concat(fr).dropna()
e1 = H.end - pd.Timedelta(minutes=1)
if e1.dt.tz is not None:
    e1 = e1.dt.tz_convert("UTC").dt.tz_localize(None)
H["day"] = e1.dt.normalize()
H["h"] = H.end.dt.hour

# forecast T and wind by hour, HARMONIE entries at the four stations, 6-31 Oct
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
        if t > hto or not (pd.Timestamp("2026-10-06", tz="UTC") < t <= pd.Timestamp("2026-11-01", tz="UTC")):
            continue
        l = te.find("location"); Tt = l.find("temperature"); Ww = l.find("windSpeed")
        if Tt is not None and Ww is not None:
            rec.append((t.hour, float(Tt.attrib["value"]), float(Ww.attrib["mps"])))
R = pd.DataFrame(rec, columns=["h", "T", "W"]).groupby("h").mean()
print("T/W entries 6-31 Oct:", len(rec))

def window(start, end, tf=None):
    sel = H[(H.day >= pd.Timestamp(start)) & (H.day <= pd.Timestamp(end))]
    res = []
    for (sid, day), g in sel.groupby(["sid", "day"]):
        if g.h.nunique() < 24:
            continue
        ghi = g.set_index("h")["ghi"]
        if tf is not None:
            ghi = tf(ghi)
        E, Hp, Gh, _ = chain_day(day, ghi, R["T"], R["W"])
        res.append((sid, day, Gh, Hp, E))
    return pd.DataFrame(res, columns=["sid", "day", "GHI", "POA", "E"])
w_all = window("2026-10-06", "2026-10-31")
w_a10 = window("2026-10-06", "2026-10-17")
w_all.to_csv(os.path.join(a.out, "a14_station_days_6_31oct.csv"), index=False)
print("station-days 6-31 Oct:", len(w_all), "days:", w_all.day.nunique(), "| 6-17 Oct:", len(w_a10), w_a10.day.nunique())

# A10-style mean observed day (6-17 Oct) for reproducibility of 7.59 kWh
mo = H[H.day <= pd.Timestamp("2026-10-17")].groupby("h").ghi.mean()
E_a10, H_a10, G_a10, _ = chain_day(pd.Timestamp("2026-10-12"), mo, Tmean, Wmean)
print("A10 reproduction (mean day, 12 Oct geometry): E %.3f kWh, POA %.3f, GHI %.3f" % (E_a10, H_a10, G_a10))

def daily_mean_over_days(w):
    d = w.groupby("day")[["GHI", "POA", "E"]].mean()      # mean over stations per day, then over days
    return d.mean(), len(d)
m_all, n_all = daily_mean_over_days(w_all); m_a10, n_a10 = daily_mean_over_days(w_a10)

tab = pd.DataFrame([
    ("PVGIS October, long-term mean 2005-2023", np.nan, PVGIS_HI_D, PVGIS_E_D),
    ("App chain, observed irradiance, 6-17 Oct 2026 (mean of station-days)", m_a10.GHI, m_a10.POA, m_a10.E),
    ("App chain, observed irradiance, 6-31 Oct 2026 (mean of station-days)", m_all.GHI, m_all.POA, m_all.E),
    ("App chain, observed mean day 6-17 Oct (A10 case)", G_a10, H_a10, E_a10),
], columns=["case", "GHI_kWh_m2_day", "POA_kWh_m2_day", "DC_energy_kWh_day_4kWp"])
tab["E_per_POA_kWh_per_kWh_m2"] = tab["DC_energy_kWh_day_4kWp"] / tab["POA_kWh_m2_day"]
tab["POA_over_GHI"] = tab["POA_kWh_m2_day"] / tab["GHI_kWh_m2_day"]
tab.to_csv(os.path.join(a.out, "a14_october_all_sky.csv"), index=False)
print(tab.round(3).to_string(index=False))
print("days used 6-17:", n_a10, " 6-31:", n_all)

# clear-sky comparison table incl. PVGIS-derived energy at PVGIS's own October E/H(i) ratio and at PR 0.86
mean_cs = cs_tab.iloc[1]
cs_out = pd.DataFrame([
    ("PVGIS Gcs(i)", np.nan, pv_cs_daily, pv_cs_daily * ratio_pv, pv_cs_daily * KWP * PR),
    ("App, mean of 1-31 Oct", mean_cs.GHI_kWh_m2_day, mean_cs.POA_kWh_m2_day, mean_cs.DC_energy_kWh_day_4kWp, np.nan),
], columns=["case", "GHI_kWh_m2_day", "POA_kWh_m2_day", "DC_energy_kWh_day_4kWp (PVGIS: Gcs(i) x 3.296)", "(PVGIS: Gcs x 4 x 0.86, no temperature)"])
cs_out.to_csv(os.path.join(a.out, "a14_clear_sky.csv"), index=False)
print(cs_out.round(3).to_string(index=False))
print("PVGIS E_d/H(i)_d = %.3f kWh per kWh/m2 (effective PR %.3f); PVGIS H(i)_d / Gcs daily = %.2f" % (ratio_pv, ratio_pv / KWP, PVGIS_HI_D / pv_cs_daily))
print("app all-sky 6-31 Oct POA / app clear-sky Oct POA = %.2f" % (m_all.POA / mean_cs.POA_kWh_m2_day))
cs_tab.to_csv(os.path.join(a.out, "a14_clear_sky_cases.csv"), index=False)

# ---------- (3) robustness of A10: apply the HARMONIE-AROME bias to each station-day instead of to the mean day
mult = window("2026-10-06", "2026-10-17", lambda g: g * 0.908)
addv = window("2026-10-06", "2026-10-17", lambda g: g.where(g <= 0, (g - 18.5).clip(lower=0)))
m_mult, _ = daily_mean_over_days(mult); m_add, _ = daily_mean_over_days(addv)
a10 = pd.DataFrame([
    ("observed irradiance (6-17 Oct station-days)", m_a10.E, np.nan, np.nan),
    ("x 0.908 (nMBE -9.2 %)", m_mult.E, m_mult.E - m_a10.E, 100 * (m_mult.E - m_a10.E) / m_a10.E),
    ("-18.5 W/m2 in daylight hours", m_add.E, m_add.E - m_a10.E, 100 * (m_add.E - m_a10.E) / m_a10.E),
], columns=["case", "DC_energy_kWh_day_4kWp", "difference_kWh_day", "difference_pct"])
a10.to_csv(os.path.join(a.out, "a14_a10_bias_per_station_day.csv"), index=False)
print(a10.round(3).to_string(index=False))
