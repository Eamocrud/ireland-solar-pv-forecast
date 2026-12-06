#!/usr/bin/env python3
"""
evaluate_forecasts.py -- verify Met Eireann WDB irradiance forecasts against pyranometers.

Usage:  python3 -I evaluate_forecasts.py --archive <forecast_archive dir> --out <output dir>
                                         [--until YYYY-MM-DD HH:MM]   (data freeze, UTC)

Reads (never writes to) the archive written by archive_forecasts.py:
  forecast_archive/forecasts/<date>/<HHMMZ>_<site>.xml.gz   raw WDB responses
  forecast_archive/observations/<stamp>_autosolHH.zip       raw pyranometer zips (TOA5)

Steps
  1. Load the one-minute CMP11 series for the four stations (J/cm2/min -> W/m2), de-duplicate,
     report coverage and gaps.
  2. Parse every forecast file: valid time, GHI, source model, model run time (termin), lead.
  3. Alignment test: compare hourly HARMONIE forecasts with the observation built four ways
     (instantaneous, preceding hour, following hour, centred).
  4. Errors by lead window and source, in W/m2 and in clear-sky index.
  5. Smart-persistence baseline (previous UTC day's observed clear-sky index held constant),
     and skill = 1 - RMSE_forecast / RMSE_baseline.

The baseline is a function (baseline_kt) so it can be swapped without touching the rest.
Clear-sky: pvlib Ineichen-Perez (default Linke turbidity lookup), the same model as the app.
"""
import argparse
import glob
import gzip
import io
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pvlib

STATIONS = {  # StationID: (name, lat, lon)
    7: ("ballyhaise", 54.0514, -7.3097),
    15: ("gurteen", 53.0531, -8.0086),
    16: ("johnstown_castle", 52.2978, -6.4967),
    17: ("malin_head", 55.3722, -7.3389),
}
NAME2ID = {v[0]: k for k, v in STATIONS.items()}
J_CM2_MIN_TO_WM2 = 10000.0 / 60.0
ZENITH_MAX = 85.0          # exclude low-sun values (as in Mayer et al. 2023)
MIN_FRAC = 0.9             # a window needs >= 90 % of its minutes
CONVENTIONS = ["instantaneous", "preceding", "following", "centred"]


# ----------------------------------------------------------------------------- observations
def load_observations(obs_dir):
    frames = []
    for zp in sorted(glob.glob(os.path.join(obs_dir, "*.zip"))):
        capture = os.path.basename(zp)[:15]
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                m = re.match(r".*_01_SRad_A_(\d{4})_M\.CR3$", name)
                if not m:
                    continue          # the hourly (_60_) files are not used
                sid = int(m.group(1))
                if sid not in STATIONS:
                    continue
                txt = z.read(name).decode("latin-1")
                df = pd.read_csv(io.StringIO(txt), skiprows=[0, 2, 3], na_values=["NAN", '"NAN"'])
                df = df.rename(columns={"TIMESTAMP": "ts"})
                df["ts"] = pd.to_datetime(df["ts"])
                df["sid"] = sid
                df["capture"] = capture
                frames.append(df[["sid", "ts", "RECORD", "CMP11_MinGlobal", "SPN1_MinGlobal", "capture"]])
    obs = pd.concat(frames, ignore_index=True)
    obs["cmp11"] = pd.to_numeric(obs["CMP11_MinGlobal"], errors="coerce") * J_CM2_MIN_TO_WM2
    obs["spn1"] = pd.to_numeric(obs["SPN1_MinGlobal"], errors="coerce") * J_CM2_MIN_TO_WM2
    return obs


def clean_observations(obs, quality_rows):
    series = {}
    for sid, g in obs.groupby("sid"):
        raw_n = len(g)
        dup = g.duplicated(["ts"], keep=False)
        # conflicting duplicates: same timestamp, different CMP11
        conflicts = (g[dup].groupby("ts")["cmp11"].nunique(dropna=False) > 1).sum()
        g = g.sort_values(["ts", "capture"]).drop_duplicates("ts", keep="last").set_index("ts")
        full = pd.date_range(g.index.min(), g.index.max(), freq="1min")
        g = g.reindex(full)
        cmp = g["cmp11"].copy()
        spn = g["spn1"].copy()
        n_nan_cmp = int(cmp.isna().sum())
        # physical screening: negative night noise -> 0 within -5 W/m2, otherwise drop; upper limit 1.5*Sc
        cmp[(cmp < 0) & (cmp > -5)] = 0.0
        cmp[(cmp < -5) | (cmp > 1500)] = np.nan
        spn[(spn < 0) & (spn > -5)] = 0.0
        spn[(spn < -5) | (spn > 1500)] = np.nan
        series[sid] = pd.DataFrame({"cmp11": cmp, "spn1": spn})
        both = pd.concat([cmp, spn], axis=1).dropna()
        ratio = (both["cmp11"].sum() / both["spn1"].sum()) if both["spn1"].sum() > 0 else np.nan
        quality_rows.append({
            "station": STATIONS[sid][0], "first": g.index.min(), "last": g.index.max(),
            "rows_raw": raw_n, "minutes_expected": len(full), "minutes_missing_cmp11": n_nan_cmp,
            "conflicting_duplicate_timestamps": int(conflicts),
            "cmp11_over_spn1_energy_ratio": round(float(ratio), 4),
        })
    return series


# ----------------------------------------------------------------------------- clear-sky
def clearsky_minutes(start, end, altitudes):
    out = {}
    idx = pd.date_range(start, end, freq="1min", tz="UTC")
    for sid, (name, lat, lon) in STATIONS.items():
        loc = pvlib.location.Location(lat, lon, tz="UTC", altitude=altitudes.get(sid, 0.0))
        cs = loc.get_clearsky(idx)["ghi"]
        zen = loc.get_solarposition(idx)["zenith"]
        df = pd.DataFrame({"cs": cs.values, "zen": zen.values}, index=idx.tz_localize(None))
        out[sid] = df
    return out


# ----------------------------------------------------------------------------- forecasts
def parse_forecast_file(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        root = ET.fromstring(f.read())
    created = pd.Timestamp(root.attrib["created"]).tz_convert("UTC").tz_localize(None)
    models = []
    for m in root.iter("model"):
        models.append((m.attrib["name"], pd.Timestamp(m.attrib["termin"]).tz_convert("UTC").tz_localize(None),
                       pd.Timestamp(m.attrib["from"]).tz_convert("UTC").tz_localize(None),
                       pd.Timestamp(m.attrib["to"]).tz_convert("UTC").tz_localize(None)))
    altitude = None
    recs = []
    for te in root.iter("time"):
        if te.attrib.get("from") != te.attrib.get("to"):
            continue
        loc = te.find("location")
        if loc is None:
            continue
        g = loc.find("globalRadiation")
        if g is None:
            continue
        if altitude is None and "altitude" in loc.attrib:
            altitude = float(loc.attrib["altitude"])
        valid = pd.Timestamp(te.attrib["from"]).tz_convert("UTC").tz_localize(None)
        cl = loc.find("cloudiness")
        recs.append({"valid": valid, "ghi_f": float(g.attrib["value"]),
                     "cloud": float(cl.attrib["percent"]) if cl is not None else np.nan})
    df = pd.DataFrame(recs).sort_values("valid").drop_duplicates("valid").reset_index(drop=True)
    df["spacing_h"] = df["valid"].diff().dt.total_seconds() / 3600.0
    df["model"] = "unknown"
    df["termin"] = pd.NaT
    for name, termin, fr, to in models:
        sel = (df["valid"] >= fr) & (df["valid"] <= to)
        df.loc[sel, "model"] = name
        df.loc[sel, "termin"] = termin
    df["lead_h"] = (df["valid"] - df["termin"]).dt.total_seconds() / 3600.0
    df["issue"] = created
    return df, altitude


def load_forecasts(fc_dir):
    frames, alts = [], {}
    for path in sorted(glob.glob(os.path.join(fc_dir, "*", "*.xml.gz"))):
        site = re.match(r"\d{4}Z_(.+)\.xml\.gz", os.path.basename(path)).group(1)
        df, alt = parse_forecast_file(path)
        df["site"] = site
        df["file"] = os.path.relpath(path, fc_dir)
        frames.append(df)
        if site in NAME2ID and alt is not None:
            alts[NAME2ID[site]] = alt
    return pd.concat(frames, ignore_index=True), alts


# ----------------------------------------------------------------------------- windows
def window_mean(minute_series, valid_times, window_min, convention):
    """Mean of a 1-minute series (stamped at the END of each minute) under one convention."""
    s = minute_series
    roll = s.rolling(window_min, min_periods=int(np.ceil(MIN_FRAC * window_min))).mean()  # covers t-w+1 .. t
    if convention == "instantaneous":
        ser = s
    elif convention == "preceding":
        ser = roll
    elif convention == "following":
        ser = roll.shift(-window_min)
    elif convention == "centred":
        ser = roll.shift(-(window_min // 2))
    else:
        raise ValueError(convention)
    return ser.reindex(valid_times).to_numpy()


def metrics(err, obs):
    err = np.asarray(err, float)
    obs = np.asarray(obs, float)
    ok = ~(np.isnan(err) | np.isnan(obs))
    err, obs = err[ok], obs[ok]
    if len(err) == 0:
        return {"n": 0}
    mean_obs = obs.mean()
    return {"n": int(len(err)), "MBE": err.mean(), "MAE": np.abs(err).mean(),
            "RMSE": float(np.sqrt((err ** 2).mean())), "mean_obs": mean_obs,
            "nMBE_%": 100 * err.mean() / mean_obs if mean_obs > 0 else np.nan,
            "nRMSE_%": 100 * np.sqrt((err ** 2).mean()) / mean_obs if mean_obs > 0 else np.nan}


# ----------------------------------------------------------------------------- baseline
def baseline_kt(obs_min, cs_min, issue_date):
    """Smart persistence: previous UTC day's energy-weighted clear-sky index (CMP11 / clear-sky),
    daylight minutes only (zenith < ZENITH_MAX). Returns NaN if the day is incomplete."""
    d0 = pd.Timestamp(issue_date).normalize() - pd.Timedelta(days=1)
    d1 = d0 + pd.Timedelta(days=1)
    o = obs_min.loc[d0:d1 - pd.Timedelta(minutes=1)]
    c = cs_min.loc[o.index]
    day = c["zen"] < ZENITH_MAX
    if day.sum() == 0:
        return np.nan
    if o[day].isna().mean() > 0.1:          # more than 10 % of daylight minutes missing
        return np.nan
    num = o[day].sum(skipna=True)
    den = c.loc[o[day].notna().reindex(c.index, fill_value=False) & day, "cs"].sum()
    return float(num / den) if den > 0 else np.nan


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--until", default=None, help="data freeze, UTC, e.g. '2026-10-17 06:00'")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    until = pd.Timestamp(args.until) if args.until else None

    # 1. observations
    obs_raw = load_observations(os.path.join(args.archive, "observations"))
    quality = []
    series = clean_observations(obs_raw, quality)
    qdf = pd.DataFrame(quality)
    qdf.to_csv(os.path.join(args.out, "obs_quality.csv"), index=False)
    print("== Observation quality\n", qdf.to_string(index=False), "\n")

    # 2. forecasts
    fc, alts = load_forecasts(os.path.join(args.archive, "forecasts"))
    if until is not None:
        fc = fc[fc["issue"] <= until]
    print("== Forecast files:", fc["file"].nunique(), " entries:", len(fc))
    print("   altitudes in responses:", {STATIONS[k][0]: v for k, v in alts.items()})
    first = fc[fc["site"].isin(NAME2ID)].groupby("file").first()
    print("   first valid hour lead (h): ", first["lead_h"].describe()[["min", "50%", "max"]].round(1).to_dict())
    comp = fc.groupby(["file", "model"]).size().unstack(fill_value=0).describe().loc[["min", "max"]]
    print("   entries per model per file (min/max):\n", comp.to_string(), "\n")

    # clear-sky on a minute grid covering all observations
    t0 = min(s.index.min() for s in series.values()).normalize()
    t1 = max(fc["valid"].max(), max(s.index.max() for s in series.values())).normalize() + pd.Timedelta(days=1)
    cs = clearsky_minutes(t0, t1, alts)

    # 3/4. paired table: one row per forecast entry at a pyranometer station
    rows = []
    for site, g in fc[fc["site"].isin(NAME2ID)].groupby("site"):
        sid = NAME2ID[site]
        obs_min = series[sid]["cmp11"]
        cs_min = cs[sid]
        g = g.copy()
        # entries whose own interval is 1 h, 3 h or 6 h (preceding-spacing inference); first entry of file = 1 h
        g["win_min"] = (g["spacing_h"].fillna(1.0).clip(1, 6) * 60).round().astype(int)
        for win in sorted(g["win_min"].unique()):
            sub = g[g["win_min"] == win]
            vt = pd.DatetimeIndex(sub["valid"])
            res = sub.copy()
            # screening zenith at the centre of the preceding window, common to all conventions
            zc = cs_min["zen"].reindex(vt - pd.Timedelta(minutes=win // 2), method="nearest").to_numpy()
            res["zen"] = zc
            for conv in CONVENTIONS:
                res["obs_" + conv] = window_mean(obs_min, vt, win, conv)
                res["cs_" + conv] = window_mean(cs_min["cs"], vt, win, conv)
            res["sid"] = sid
            rows.append(res)
    paired = pd.concat(rows, ignore_index=True)
    paired = paired[(paired["zen"] < ZENITH_MAX)]
    paired["issue_date"] = paired["issue"].dt.normalize()
    paired["valid_date"] = paired["valid"].dt.normalize()
    # only entries that have observations (valid time within the observation record)
    paired = paired.dropna(subset=["obs_preceding"], how="all")

    # 3. alignment test: hourly HARMONIE entries, common sample
    hh = paired[(paired["model"] == "harmonie") & (paired["win_min"] == 60)].copy()
    hh = hh.dropna(subset=["obs_" + c for c in CONVENTIONS])
    arows = []
    for conv in CONVENTIONS:
        m = metrics(hh["ghi_f"] - hh["obs_" + conv], hh["obs_" + conv])
        m["convention"] = conv
        # correlation of forecast and observation
        m["corr"] = float(np.corrcoef(hh["ghi_f"], hh["obs_" + conv])[0, 1]) if len(hh) > 2 else np.nan
        arows.append(m)
    adf = pd.DataFrame(arows)[["convention", "n", "MBE", "MAE", "RMSE", "mean_obs", "nMBE_%", "nRMSE_%", "corr"]]
    adf.to_csv(os.path.join(args.out, "alignment_test.csv"), index=False)
    print("== Alignment test (hourly HARMONIE entries, common sample, W/m2)\n", adf.round(2).to_string(index=False), "\n")
    best = adf.sort_values("RMSE").iloc[0]["convention"]
    print("   lowest-RMSE convention:", best, "\n")

    # 3b. lag scan: slide the 60-minute observation window in 15-minute steps (lag 0 = preceding hour,
    #     +30 = centred, +60 = following). Tests the timestamp convention more finely than four options.
    lrows2 = []
    for lag in range(-120, 121, 15):
        errs, obsv, fv = [], [], []
        for sid in STATIONS:
            gs = hh[hh["sid"] == sid]
            if gs.empty:
                continue
            roll = series[sid]["cmp11"].rolling(60, min_periods=54).mean()
            o = roll.reindex(pd.DatetimeIndex(gs["valid"]) + pd.Timedelta(minutes=lag)).to_numpy()
            errs.append(gs["ghi_f"].to_numpy() - o); obsv.append(o); fv.append(gs["ghi_f"].to_numpy())
        e, o, f = np.concatenate(errs), np.concatenate(obsv), np.concatenate(fv)
        ok = ~np.isnan(o)
        lrows2.append({"lag_min": lag, "n": int(ok.sum()), "MBE": e[ok].mean(),
                       "RMSE": float(np.sqrt((e[ok] ** 2).mean())), "corr": float(np.corrcoef(f[ok], o[ok])[0, 1])})
    lagdf = pd.DataFrame(lrows2)
    lagdf.to_csv(os.path.join(args.out, "lag_scan.csv"), index=False)
    print("== Lag scan (hourly HARMONIE; 60-min observation window ending at valid time + lag)\n",
          lagdf.round(3).to_string(index=False), "\n")

    # alignment test by spacing class for ECMWF (do 3 h / 6 h values behave as interval means?)
    erows = []
    for (model, win), g in paired.groupby(["model", "win_min"]):
        g = g.dropna(subset=["obs_" + c for c in CONVENTIONS])
        if len(g) < 5:
            continue
        for conv in CONVENTIONS:
            m = metrics(g["ghi_f"] - g["obs_" + conv], g["obs_" + conv])
            m.update({"model": model, "spacing_min": win, "convention": conv})
            erows.append(m)
    edf = pd.DataFrame(erows)
    if len(edf):
        edf = edf[["model", "spacing_min", "convention", "n", "MBE", "MAE", "RMSE", "mean_obs", "nMBE_%", "nRMSE_%"]]
        edf.to_csv(os.path.join(args.out, "alignment_by_model_spacing.csv"), index=False)
        print("== Alignment by model and spacing\n", edf.round(2).to_string(index=False), "\n")

    # 4/5. lead-window metrics under the chosen convention + baseline
    conv = best
    paired["obs"] = paired["obs_" + conv]
    paired["cs_conv"] = paired["cs_" + conv]
    paired = paired.dropna(subset=["obs", "cs_conv"])
    paired["kt_o"] = paired["obs"] / paired["cs_conv"]
    paired["kt_f"] = paired["ghi_f"] / paired["cs_conv"]
    # baseline per (station, issue date)
    bl = {}
    for (sid, idate), _ in paired.groupby(["sid", "issue_date"]):
        bl[(sid, idate)] = baseline_kt(series[sid]["cmp11"], cs[sid], idate)
    paired["kt_base"] = [bl[(s, d)] for s, d in zip(paired["sid"], paired["issue_date"])]
    paired["ghi_base"] = paired["kt_base"] * paired["cs_conv"]
    # The last edge is 241, not 240: the longest forecast lead is exactly 240.0 h, and the half-open bin
    # [168, 240) dropped those pairs (12 pairs, 6-hourly ECMWF) from the lead table without any message.
    paired["lead_bin"] = pd.cut(paired["lead_h"], [0, 12, 24, 36, 48, 72, 96, 120, 144, 168, 240, 241],
                                right=False).astype(str)
    paired.to_csv(os.path.join(args.out, "paired_entries.csv"), index=False)

    lrows = []
    for (model, win, lb), g in paired.groupby(["model", "win_min", "lead_bin"]):
        m = metrics(g["ghi_f"] - g["obs"], g["obs"])
        mk = metrics(g["kt_f"] - g["kt_o"], g["kt_o"])
        gb = g.dropna(subset=["ghi_base"])
        mb = metrics(gb["ghi_base"] - gb["obs"], gb["obs"])
        mf_b = metrics(gb["ghi_f"] - gb["obs"], gb["obs"]) if len(gb) else {"n": 0}
        skill = (1 - mf_b["RMSE"] / mb["RMSE"]) if mb.get("n", 0) > 0 and mb.get("RMSE", 0) > 0 else np.nan
        lrows.append({"model": model, "spacing_min": win, "lead_h": lb, "n": m["n"], "n_days": g["valid_date"].nunique(),
                      "MBE": m.get("MBE"), "MAE": m.get("MAE"), "RMSE": m.get("RMSE"), "nRMSE_%": m.get("nRMSE_%"),
                      "kt_MBE": mk.get("MBE"), "kt_RMSE": mk.get("RMSE"),
                      "n_with_baseline": mb["n"], "RMSE_fcst_on_baseline_set": mf_b.get("RMSE"),
                      "RMSE_baseline": mb.get("RMSE"), "skill": skill})
    ldf = pd.DataFrame(lrows).sort_values(["model", "spacing_min", "lead_h"])
    ldf.to_csv(os.path.join(args.out, "lead_metrics.csv"), index=False)
    print(f"== Lead-window metrics (convention: {conv}; W/m2; kt metrics in clear-sky index)\n",
          ldf.round(3).to_string(index=False), "\n")

    # per-station and per-day summaries for the day-ahead HARMONIE entries
    d1 = paired[(paired["model"] == "harmonie") & (paired["win_min"] == 60)]
    srows = []
    for key, g in d1.groupby(d1["sid"].map(lambda i: STATIONS[i][0])):
        m = metrics(g["ghi_f"] - g["obs"], g["obs"]); m["station"] = key; srows.append(m)
    sdf = pd.DataFrame(srows)[["station", "n", "MBE", "MAE", "RMSE", "mean_obs", "nRMSE_%"]]
    sdf.to_csv(os.path.join(args.out, "by_station.csv"), index=False)
    print("== HARMONIE hourly by station\n", sdf.round(2).to_string(index=False), "\n")
    drows = []
    for key, g in d1.groupby("valid_date"):
        m = metrics(g["ghi_f"] - g["obs"], g["obs"]); m["valid_date"] = key.date(); m["mean_kt_obs"] = g["kt_o"].mean()
        drows.append(m)
    ddf = pd.DataFrame(drows)[["valid_date", "n", "MBE", "MAE", "RMSE", "mean_obs", "mean_kt_obs"]]
    ddf.to_csv(os.path.join(args.out, "by_valid_day.csv"), index=False)
    print("== HARMONIE hourly by valid day\n", ddf.round(2).to_string(index=False), "\n")
    print("Done. Files written to", args.out)


if __name__ == "__main__":
    sys.exit(main())
