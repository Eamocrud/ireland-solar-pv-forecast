#!/usr/bin/env python3
"""
evaluate_map.py -- evaluation of the national clear-sky-index map (Section 4.3 / Chapter 5).

Usage (run from a different working directory, with -I, on untrusted data):
    python3 -I evaluate_map.py --archive <forecast_archive> --out <dir> \
        [--until 'YYYY-MM-DD'] [--eval-script /path/to/evaluate_forecasts.py]

Inputs (all from the verification archive):
    map_points/summary/*.csv      per-point daily mean clear-sky index of each 05:30 UTC run
    map_points/raw/<run>/*.xml.gz raw API response of each grid point (for the offline tests)
    forecasts/ and observations/  station forecasts and CMP11 one-minute data (as in evaluate_forecasts.py)

What it does
    1. Reproduces the production clear-sky index from the raw responses and compares it with the stored
       summary (a check of the pipeline, not of the forecast).
    2. Leave-one-out cross-validation (LOOCV) of the production interpolator (ordinary kriging, linear
       variogram, coordinates in degrees) on each day's valid points, against three simple interpolators
       (mean of the other points, nearest neighbour, inverse-distance weighting).
    3. Compares the kriged value at the four pyranometer stations (which are not grid points) with
       (A) the observed daily index, (B) the station's own forecast index (no interpolation), and
       (C) kriged versus station forecast (interpolation alone).
    4. Optional offline tests: kriging in EPSG:2157 metres instead of degrees, and an interval-mean
       clear-sky denominator instead of the timestamp denominator.
Nothing here changes production code or data.
"""
import argparse
import glob
import gzip
import importlib.util
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pvlib
from pykrige.ok import OrdinaryKriging
from pyproj import Transformer

MIN_ELEV = 10.0          # production MIN_SOLAR_ELEVATION
MAX_KT = 1.3             # production MAX_PLAUSIBLE_KT
TO_ITM = Transformer.from_crs("EPSG:4326", "EPSG:2157", always_xy=True)


# ----------------------------------------------------------------------------- helpers
def load_eval_module(path):
    spec = importlib.util.spec_from_file_location("evaluate_forecasts", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_raw_entries(path):
    """Instantaneous (from == to) globalRadiation records, as production fetch_ghi_series does."""
    with gzip.open(path, "rb") as f:
        root = ET.fromstring(f.read().decode("utf-8"))
    out = []
    for t in root.iter("time"):
        if t.attrib.get("from") != t.attrib.get("to"):
            continue
        loc = t.find("location")
        if loc is None:
            continue
        g = loc.find("globalRadiation")
        if g is None or g.attrib.get("value") is None:
            continue
        out.append((pd.to_datetime(t.attrib["from"]), float(g.attrib["value"])))
    return out


def day_clearsky(lat, lon, date, altitude=0.0):
    """Minute-resolution Ineichen-Perez clear-sky GHI and apparent elevation for a UTC day plus the hour before."""
    idx = pd.date_range(pd.Timestamp(date, tz="UTC") - pd.Timedelta(hours=2),
                        pd.Timestamp(date, tz="UTC") + pd.Timedelta(hours=26), freq="1min")
    loc = pvlib.location.Location(lat, lon, tz="UTC", altitude=altitude)
    cs = loc.get_clearsky(idx, model="ineichen")["ghi"]
    el = loc.get_solarposition(idx)["apparent_elevation"]
    return cs, el


def kt_entries(entries, date, cs, el, interval_mean=False, window_min=60):
    """Production recipe for one point and day. Returns the list of kt values kept and the discard counts.
    interval_mean=True replaces the timestamp denominator with the mean clear-sky over the preceding
    window (the convention of the point forecast)."""
    kts, times = [], []
    n_sun = n_cs = n_cap = 0
    for dt, ghi in entries:
        if dt.date() != date:
            continue
        t = pd.Timestamp(dt).tz_convert("UTC") if pd.Timestamp(dt).tzinfo else pd.Timestamp(dt, tz="UTC")
        if el.loc[t] < MIN_ELEV:
            n_sun += 1
            continue
        if interval_mean:
            den = cs.loc[t - pd.Timedelta(minutes=window_min - 1): t].mean()
        else:
            den = cs.loc[t]
        if den <= 1:
            n_cs += 1
            continue
        kt = ghi / den
        if kt > MAX_KT:
            n_cap += 1
            continue
        kts.append(kt)
        times.append(t)
    return kts, times, (n_sun, n_cs, n_cap)


def krige_points(lon, lat, kt, qlon, qlat, projected=False):
    """Production interpolator: ordinary kriging, linear variogram. Returns predictions at query points."""
    x, y, qx, qy = lon, lat, qlon, qlat
    if projected:
        x, y = TO_ITM.transform(lon, lat)
        qx, qy = TO_ITM.transform(qlon, qlat)
        x, y, qx, qy = map(np.asarray, (x, y, qx, qy))
    if np.nanstd(kt) < 1e-6:
        return np.full(len(qx), float(np.mean(kt)))
    ok = OrdinaryKriging(x, y, kt, variogram_model="linear", verbose=False, enable_plotting=False)
    z, _ = ok.execute("points", qx, qy)
    return np.asarray(z)


def idw(lon, lat, kt, qlon, qlat, power=2.0):
    d = np.hypot((lon - qlon) * np.cos(np.radians(qlat)), lat - qlat)
    w = 1.0 / np.maximum(d, 1e-9) ** power
    return float(np.sum(w * kt) / np.sum(w))


def nearest(lon, lat, kt, qlon, qlat):
    d = np.hypot((lon - qlon) * np.cos(np.radians(qlat)), lat - qlat)
    return float(kt[np.argmin(d)])


def stats(err):
    err = np.asarray(err, dtype=float)
    err = err[~np.isnan(err)]
    if len(err) == 0:
        return dict(n=0, MBE=np.nan, MAE=np.nan, RMSE=np.nan)
    return dict(n=len(err), MBE=err.mean(), MAE=np.abs(err).mean(), RMSE=float(np.sqrt((err ** 2).mean())))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--until", default=None, help="last run date to include, e.g. 2026-10-17")
    ap.add_argument("--eval-script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate_forecasts.py"))
    ap.add_argument("--skip-optional", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ef = load_eval_module(args.eval_script)

    mp = os.path.join(args.archive, "map_points")
    sums = sorted(glob.glob(os.path.join(mp, "summary", "*.csv")))
    days = []
    for p in sums:
        df = pd.read_csv(p)
        d = pd.Timestamp(df["target_date"].iloc[0]).date()
        if args.until and pd.Timestamp(d) > pd.Timestamp(args.until):
            continue
        days.append((d, os.path.basename(p)[:-4], df))
    print(f"Runs: {len(days)}  ({days[0][0]} to {days[-1][0]})")

    # ---- run completeness (retry rule)
    comp = []
    for d, run, df in days:
        comp.append(dict(date=d, run=run, points=len(df), ok=int((df.status == "ok").sum()),
                         missing=int((df.status != "ok").sum()),
                         statuses=";".join(f"{k}:{v}" for k, v in df.status.value_counts().items() if k != "ok")))
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(args.out, "map_run_completeness.csv"), index=False)
    allp = pd.concat([df.assign(date=d) for d, _, df in days])
    allp["key"] = allp.lat.round(3).astype(str) + "_" + allp.lon.round(3).astype(str)
    miss = allp[allp.status != "ok"].groupby("key").size().sort_values(ascending=False)
    miss.to_csv(os.path.join(args.out, "map_points_missing_by_point.csv"), header=["runs_missing"])
    print("\n== Run completeness\n", comp[["date", "points", "ok", "missing"]].to_string(index=False))
    print("   points missing in 3 or more runs:", int((miss >= 3).sum()), " maximum:", int(miss.max()) if len(miss) else 0)

    # ---- 1. reproduce production kt from raw responses (and the interval-mean variant)
    repro, kt_tab = [], {}
    cs_cache = {}
    for d, run, df in days:
        raw_dir = os.path.join(mp, "raw", run)
        ok = df[df.status == "ok"].reset_index(drop=True)
        rows = []
        for _, r in ok.iterrows():
            fn = os.path.join(raw_dir, f"{r.lat:.3f}_{r.lon:.3f}.xml.gz")
            if not os.path.exists(fn):
                rows.append((r.lat, r.lon, r.kt, np.nan, np.nan, np.nan))
                continue
            entries = read_raw_entries(fn)
            key = (round(r.lat, 4), round(r.lon, 4), d)
            if key not in cs_cache:
                cs_cache[key] = day_clearsky(r.lat, r.lon, d)
            cs, el = cs_cache[key]
            k0, _, _ = kt_entries(entries, d, cs, el, interval_mean=False)
            k1, _, _ = kt_entries(entries, d, cs, el, interval_mean=True) if not args.skip_optional else ([np.nan], None, None)
            rows.append((r.lat, r.lon, r.kt, float(np.mean(k0)) if k0 else np.nan,
                         float(np.mean(k1)) if k1 else np.nan, len(k0)))
        t = pd.DataFrame(rows, columns=["lat", "lon", "kt_stored", "kt_recomputed", "kt_intervalmean", "n_valid"])
        kt_tab[d] = t
        diff = (t.kt_recomputed - t.kt_stored).abs()
        repro.append(dict(date=d, points=len(t), with_raw=int(t.kt_recomputed.notna().sum()),
                          max_abs_diff=float(diff.max()),
                          mean_kt=float(t.kt_stored.mean()),
                          mean_diff_intervalmean_minus_timestamp=float((t.kt_intervalmean - t.kt_recomputed).mean()),
                          max_abs_diff_intervalmean=float((t.kt_intervalmean - t.kt_recomputed).abs().max())))
        print(f"  reproduced {d}: max |recomputed - stored| = {repro[-1]['max_abs_diff']:.2e}")
    repro = pd.DataFrame(repro)
    repro.to_csv(os.path.join(args.out, "map_kt_reproduction.csv"), index=False)

    # ---- 2. LOOCV
    methods = ["krig_deg", "krig_itm", "krig_intervalmean", "mean_others", "nearest", "idw2"]
    loo_rows = []
    for d, run, df in days:
        t = kt_tab[d]
        for fieldname, col in (("timestamp", "kt_stored"), ("intervalmean", "kt_intervalmean")):
            if fieldname == "intervalmean" and args.skip_optional:
                continue
            tt = t.dropna(subset=[col]).reset_index(drop=True)
            lon, lat, kt = tt.lon.values, tt.lat.values, tt[col].values
            n = len(tt)
            for i in range(n):
                m = np.ones(n, bool)
                m[i] = False
                rec = dict(date=d, field=fieldname, lat=lat[i], lon=lon[i], kt=kt[i], n_train=n - 1)
                try:
                    rec["krig_deg"] = float(krige_points(lon[m], lat[m], kt[m], lon[i:i + 1], lat[i:i + 1])[0])
                except Exception:
                    rec["krig_deg"] = np.nan
                if fieldname == "timestamp" and not args.skip_optional:
                    try:
                        rec["krig_itm"] = float(krige_points(lon[m], lat[m], kt[m], lon[i:i + 1], lat[i:i + 1], projected=True)[0])
                    except Exception:
                        rec["krig_itm"] = np.nan
                rec["mean_others"] = float(kt[m].mean())
                rec["nearest"] = nearest(lon[m], lat[m], kt[m], lon[i], lat[i])
                rec["idw2"] = idw(lon[m], lat[m], kt[m], lon[i], lat[i])
                loo_rows.append(rec)
        print(f"  LOOCV {d} done")
    loo = pd.DataFrame(loo_rows)
    loo.to_csv(os.path.join(args.out, "loocv_points.csv"), index=False)

    summ = []
    for (d, fld), g in loo.groupby(["date", "field"]):
        row = dict(date=d, field=fld, n=len(g), kt_mean=g.kt.mean(), kt_sd=g.kt.std())
        for m in ["krig_deg", "krig_itm", "mean_others", "nearest", "idw2"]:
            if m in g and g[m].notna().any():
                s = stats(g[m] - g.kt)
                row.update({f"{m}_MBE": s["MBE"], f"{m}_MAE": s["MAE"], f"{m}_RMSE": s["RMSE"]})
        row["skill_vs_mean"] = 1 - row["krig_deg_RMSE"] / row["mean_others_RMSE"] if row["mean_others_RMSE"] > 0 else np.nan
        row["skill_vs_nearest"] = 1 - row["krig_deg_RMSE"] / row["nearest_RMSE"] if row["nearest_RMSE"] > 0 else np.nan
        row["skill_vs_idw"] = 1 - row["krig_deg_RMSE"] / row["idw2_RMSE"] if row["idw2_RMSE"] > 0 else np.nan
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.out, "loocv_by_day.csv"), index=False)
    ts = summ[summ.field == "timestamp"]
    print("\n== LOOCV by day (timestamp denominator, production design)\n",
          ts[["date", "n", "kt_mean", "kt_sd", "krig_deg_MBE", "krig_deg_MAE", "krig_deg_RMSE", "mean_others_RMSE",
              "nearest_RMSE", "idw2_RMSE", "skill_vs_mean"]].round(3).to_string(index=False))
    pooled = {}
    tl = loo[loo.field == "timestamp"]
    for m in ["krig_deg", "krig_itm", "mean_others", "nearest", "idw2"]:
        if m in tl and tl[m].notna().any():
            pooled[m] = stats(tl[m] - tl.kt)
    pooled = pd.DataFrame(pooled).T
    pooled["n_days"] = tl.date.nunique()
    pooled.to_csv(os.path.join(args.out, "loocv_pooled.csv"))
    print("\n== LOOCV pooled over days (all held-out points)\n", pooled.round(4).to_string())
    if not args.skip_optional:
        il = loo[loo.field == "intervalmean"]
        print("\n== LOOCV, interval-mean denominator field (kriged in degrees)\n",
              pd.DataFrame({"krig_deg": stats(il.krig_deg - il.kt), "mean_others": stats(il.mean_others - il.kt)}).T.round(4).to_string())

    # ---- 3. stations
    fc_all, alts = ef.load_forecasts(os.path.join(args.archive, "forecasts"))
    obs_raw = ef.load_observations(os.path.join(args.archive, "observations"))
    qual = []
    series = ef.clean_observations(obs_raw, qual)
    srows = []
    for d, run, df in days:
        t = kt_tab[d]
        tt = t.dropna(subset=["kt_stored"])
        lon, lat, kt = tt.lon.values, tt.lat.values, tt.kt_stored.values
        tt2 = t.dropna(subset=["kt_intervalmean"]) if not args.skip_optional else None
        for sid, (name, slat, slon) in ef.STATIONS.items():
            f = fc_all[(fc_all.site == name) & (fc_all.issue.dt.date == d)]
            f = f[f.valid.dt.date == d]
            if f.empty or d < series[sid].index.min().date():
                continue
            cs, el = day_clearsky(slat, slon, d)           # altitude 0, as in the map
            entries = [(pd.Timestamp(v), g) for v, g in zip(f.valid, f.ghi_f)]
            # observations: preceding-hour mean at each entry time (>= 90 % of minutes)
            obs_roll = series[sid]["cmp11"].rolling(60, min_periods=54).mean()
            obs_roll.index = obs_roll.index.tz_localize("UTC") if obs_roll.index.tz is None else obs_roll.index
            rec = dict(date=d, station=name, kriged_deg=float(krige_points(lon, lat, kt, [slon], [slat])[0]))
            if not args.skip_optional:
                rec["kriged_itm"] = float(krige_points(lon, lat, kt, [slon], [slat], projected=True)[0])
                rec["kriged_intervalmean"] = float(krige_points(tt2.lon.values, tt2.lat.values, tt2.kt_intervalmean.values, [slon], [slat])[0])
            for tag, im in (("", False), ("_intervalmean", True)):
                if im and args.skip_optional:
                    continue
                ktf, times, _ = kt_entries(entries, d, cs, el, interval_mean=im)
                ktf_s = pd.Series(ktf, index=times)
                ko = []
                for tm in times:
                    o = obs_roll.get(tm, np.nan)
                    if pd.isna(o):
                        ko.append(np.nan)
                        continue
                    den = cs.loc[tm - pd.Timedelta(minutes=59): tm].mean() if im else cs.loc[tm]
                    ko.append(o / den if den > 1 else np.nan)
                ko_s = pd.Series(ko, index=times)
                both = pd.concat([ktf_s, ko_s], axis=1, keys=["f", "o"])
                both = both[(both.o <= MAX_KT)].dropna()     # same cap on the observed ratio, same time set
                rec["n_hours" + tag] = len(both)
                rec["kt_fc_station" + tag] = float(both.f.mean()) if len(both) else np.nan
                rec["kt_obs_station" + tag] = float(both.o.mean()) if len(both) else np.nan
            srows.append(rec)
    st = pd.DataFrame(srows)
    st.to_csv(os.path.join(args.out, "stations_by_day.csv"), index=False)
    print("\n== Station comparison per day (production design)\n",
          st[["date", "station", "n_hours", "kriged_deg", "kt_fc_station", "kt_obs_station"]].round(3).to_string(index=False))

    def pair_stats(a, b):
        e = (st[a] - st[b]).dropna()
        s = stats(e)
        s["corr"] = float(st[[a, b]].dropna().corr().iloc[0, 1]) if len(e) > 2 else np.nan
        return s

    comp_rows = {
        "A: kriged map vs observed": pair_stats("kriged_deg", "kt_obs_station"),
        "B: station forecast vs observed (no interpolation)": pair_stats("kt_fc_station", "kt_obs_station"),
        "C: kriged map vs station forecast (interpolation only)": pair_stats("kriged_deg", "kt_fc_station"),
    }
    if not args.skip_optional:
        comp_rows["A (ITM kriging) vs observed"] = pair_stats("kriged_itm", "kt_obs_station")
        comp_rows["A (interval-mean denominator) vs observed"] = pair_stats("kriged_intervalmean", "kt_obs_station_intervalmean")
        comp_rows["B (interval-mean denominator)"] = pair_stats("kt_fc_station_intervalmean", "kt_obs_station_intervalmean")
    cmp_df = pd.DataFrame(comp_rows).T
    cmp_df["n_days"] = st.date.nunique()
    cmp_df.to_csv(os.path.join(args.out, "stations_summary.csv"))
    print("\n== Station comparison summary (station-days; clear-sky index)\n", cmp_df.round(4).to_string())
    print("\n== Station comparison by station (A: kriged vs observed)")
    for name, g in st.groupby("station"):
        s = stats(g.kriged_deg - g.kt_obs_station)
        print(f"   {name:18s} n={s['n']:2d}  MBE={s['MBE']:+.3f}  MAE={s['MAE']:.3f}  RMSE={s['RMSE']:.3f}")

    # ---- reproduction summary
    print("\n== Reproduction of the stored kt from raw responses\n",
          repro[["date", "points", "with_raw", "max_abs_diff", "mean_diff_intervalmean_minus_timestamp"]].to_string(index=False))
    print("\nDone. Files written to", args.out)


if __name__ == "__main__":
    main()
