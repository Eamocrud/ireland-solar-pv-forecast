#!/usr/bin/env python3
"""A11: how often the clear-sky-index caps trigger.

(1) Point-forecast chain (main.py): kt = API mean / mean clear-sky over the interval, capped at MAX_WINDOW_KT = 1.6
    (clipped, the interval is kept). Replayed on every archived response (7 sites x 12 issue days, 6-17 Oct)
    with the deployed fetch_forecast_rows and the same sub-step layout as _power_preceding.
(2) National map (raster.py): an entry with kt > 1.3 is DISCARDED (not clipped) before the daily mean. Replayed on the
    raw responses of the 10 map runs (8-17 Oct) with evaluate_map.kt_entries (timestamp denominator = production;
    interval-mean denominator for A4).

Usage: python3 -I a11_caps.py --archive <forecast_archive> --main <main.py> --evalmap <evaluate_map.py> --evalscript <evaluate_forecasts.py> --out <dir>
"""
import argparse, glob, gzip, importlib.util, os, sys, types
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for k in ("archive", "main", "evalmap", "evalscript", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
app = load(a.main, "main"); em = load(a.evalmap, "evaluate_map")
CAP = app.MAX_WINDOW_KT; SUB = app.SUBSTEP_MINUTES

# ------------------------------------------------------------------ (1) point forecast, cap 1.6
class Fake:  # stands in for requests.get
    status_code = 200
    def __init__(self, t): self.text = t
rows = []
for f in sorted(glob.glob(os.path.join(a.archive, "forecasts", "2026-10-*", "*.xml.gz"))):
    d = os.path.basename(os.path.dirname(f))
    if not ("2026-10-06" <= d <= "2026-10-17"):
        continue
    site = os.path.basename(f).split("Z_")[1][:-7]
    txt = gzip.open(f, "rt", encoding="utf-8").read()
    app.requests.get = lambda url, timeout=30, _t=txt: Fake(_t)
    # coordinates are only used in the URL; the sites' real coordinates matter for the sun, so read them from the file
    import re
    m = re.search(r'latitude="([\d.\-]+)" longitude="([\d.\-]+)"', txt); lat, lon = float(m.group(1)), float(m.group(2))
    df = app.fetch_forecast_rows(lat, lon)
    loc = app.pvlib.location.Location(lat, lon, tz="UTC", altitude=0)
    for i, (t, hrs, g) in enumerate(zip(df["datetime"], df["interval_hours"], df["globalRadiation"])):
        wm = hrs * 60.0; n = max(1, int(np.ceil(wm / SUB))); step = pd.Timedelta(minutes=wm / n)
        mids = pd.DatetimeIndex(t - pd.Timedelta(minutes=wm) + step * np.arange(n) + step / 2)
        cs = loc.get_clearsky(mids, model="ineichen")["ghi"].values
        csm = cs.mean()
        day = csm > 1.0
        raw = g / csm if day else np.nan
        rows.append(dict(issue=d, site=site, valid_end=t, hours=hrs, n_sub=n, n_sub_sunlit=int((cs > 1).sum()),
                         api_ghi=g, cs_mean=csm, kt_raw=raw, daytime=day, capped=bool(day and raw > CAP)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "a11_point_forecast_intervals.csv"), index=False)
Dt = R[R.daytime]; C = Dt[Dt.capped]
summary = {"responses": R.groupby(["issue", "site"]).ngroups, "intervals_all": len(R), "intervals_daytime(cs_mean>1)": len(Dt),
           "intervals_capped": len(C), "pct_of_daytime_intervals": 100 * len(C) / len(Dt),
           "substeps_in_daytime_intervals": int(Dt.n_sub.sum()), "substeps_in_capped_intervals": int(C.n_sub.sum()),
           "sunlit_substeps_in_capped_intervals": int(C.n_sub_sunlit.sum()),
           "sunlit_substeps_in_daytime_intervals": int(Dt.n_sub_sunlit.sum()),
           "max_kt_raw": float(Dt.kt_raw.max()),
           "GHI_removed_by_cap_kWh_m2_total": float(((C.kt_raw - CAP) * C.cs_mean * C.hours).sum() / 1000),
           "GHI_in_daytime_intervals_kWh_m2_total": float((Dt.api_ghi * Dt.hours).sum() / 1000)}
pd.Series(summary).to_csv(os.path.join(a.out, "a11_point_forecast_summary.csv"), header=["value"])
Dt = Dt.assign(spacing=Dt.hours.round().astype(int).astype(str) + " h")
bysp = Dt.groupby("spacing").agg(daytime_intervals=("capped", "size"), capped=("capped", "sum"), max_kt=("kt_raw", "max"))
bysp["pct"] = 100 * bysp.capped / bysp.daytime_intervals
bysp.to_csv(os.path.join(a.out, "a11_point_forecast_by_spacing.csv"))
byc = C.groupby(["issue", "site", "valid_end"]).size().reset_index(name="n")
print("== 1.6 cap, point forecast\n", pd.Series(summary).round(4).to_string()); print(bysp.round(3)); print(C[["issue","site","valid_end","hours","api_ghi","cs_mean","kt_raw"]].round(2).to_string())

# ------------------------------------------------------------------ (2) map, cap 1.3
mp = os.path.join(a.archive, "map_points")
cs_cache = {}; out = []
for p in sorted(glob.glob(os.path.join(mp, "summary", "*.csv"))):
    sm = pd.read_csv(p); d = pd.Timestamp(sm["target_date"].iloc[0]).date()
    if not (pd.Timestamp("2026-10-08").date() <= d <= pd.Timestamp("2026-10-17").date()):
        continue
    run = os.path.basename(p)[:-4]
    for _, r in sm[sm.status == "ok"].iterrows():
        fn = os.path.join(mp, "raw", run, f"{r.lat:.3f}_{r.lon:.3f}.xml.gz")
        if not os.path.exists(fn):
            continue
        entries = em.read_raw_entries(fn)
        key = (round(r.lat, 4), round(r.lon, 4), d)
        if key not in cs_cache:
            cs_cache[key] = em.day_clearsky(r.lat, r.lon, d)
        cs, el = cs_cache[key]
        for tag, im in (("timestamp", False), ("intervalmean", True)):
            kts, times, (n_sun, n_cs, n_cap) = em.kt_entries(entries, d, cs, el, interval_mean=im)
            # raw (uncapped) mean for the effect size
            raw_k = []; dh = []
            for dt, ghi in entries:
                if dt.date() != d: continue
                t = pd.Timestamp(dt).tz_convert("UTC") if pd.Timestamp(dt).tzinfo else pd.Timestamp(dt, tz="UTC")
                if el.loc[t] < em.MIN_ELEV: continue
                den = cs.loc[t - pd.Timedelta(minutes=59): t].mean() if im else cs.loc[t]
                if den <= 1: continue
                raw_k.append(ghi / den)
                if ghi / den > em.MAX_KT: dh.append(t.hour)
            out.append(dict(date=d, lat=r.lat, lon=r.lon, denominator=tag, n_entries=len(kts) + n_cap, n_discarded=n_cap,
                            mean_kt_kept=float(np.mean(kts)) if kts else np.nan,
                            mean_kt_if_all_kept=float(np.mean(raw_k)) if raw_k else np.nan, discard_hours=";".join(map(str, dh))))
M = pd.DataFrame(out); M.to_csv(os.path.join(a.out, "a11_map_cap_by_point_day.csv"), index=False)
res = []
for den, g in M.groupby("denominator"):
    for d, gd in g.groupby("date"):
        res.append(dict(denominator=den, date=d, points=len(gd), points_with_discard=int((gd.n_discarded > 0).sum()),
                        entries=int(gd.n_entries.sum()), discarded=int(gd.n_discarded.sum()),
                        pct_discarded=100 * gd.n_discarded.sum() / gd.n_entries.sum(),
                        max_discard_per_point=int(gd.n_discarded.max()),
                        mean_shift_if_kept=float((gd.mean_kt_if_all_kept - gd.mean_kt_kept).mean()),
                        max_shift_if_kept=float((gd.mean_kt_if_all_kept - gd.mean_kt_kept).max())))
    res.append(dict(denominator=den, date="all", points=len(g), points_with_discard=int((g.n_discarded > 0).sum()),
                    entries=int(g.n_entries.sum()), discarded=int(g.n_discarded.sum()),
                    pct_discarded=100 * g.n_discarded.sum() / g.n_entries.sum(),
                    max_discard_per_point=int(g.n_discarded.max()),
                    mean_shift_if_kept=float((g.mean_kt_if_all_kept - g.mean_kt_kept).mean()),
                    max_shift_if_kept=float((g.mean_kt_if_all_kept - g.mean_kt_kept).max())))
S = pd.DataFrame(res); S.to_csv(os.path.join(a.out, "a11_map_cap_by_day.csv"), index=False)
bp = M[M.denominator == "timestamp"].groupby(["lat", "lon"]).agg(days=("date", "size"), discarded=("n_discarded", "sum"), entries=("n_entries", "sum")).reset_index()
bp.sort_values("discarded", ascending=False).to_csv(os.path.join(a.out, "a11_map_cap_by_point.csv"), index=False)
hrs = {}
for den, g in M.groupby("denominator"):
    h = pd.Series([int(x) for v in g.discard_hours.dropna() for x in str(v).split(";") if x != ""]).value_counts().sort_index()
    hrs[den] = h
pd.DataFrame(hrs).fillna(0).astype(int).to_csv(os.path.join(a.out, "a11_map_cap_by_hour.csv"), index_label="hour_utc")
print("\ndiscards by UTC hour\n", pd.DataFrame(hrs).fillna(0).astype(int).to_string())
print("\n== 1.3 cap, map\n", S.round(4).to_string(index=False)); print("\nby point (top)\n", bp.sort_values("discarded", ascending=False).head(8).to_string(index=False),
      "\npoints with any discard:", int((bp.discarded > 0).sum()), "of", len(bp))
