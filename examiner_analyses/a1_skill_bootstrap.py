#!/usr/bin/env python3
"""A1: day-block bootstrap intervals for the skill scores of Table 5.2 and the pooled skill of each model.

Usage: python3 -I a1_skill_bootstrap.py --paired <paired_entries.csv> --out <dir> [--reps 2000] [--seed 20261205]

Input is paired_entries.csv written by evaluate_forecasts.py at the 18 Oct freeze (preceding-interval
convention). Skill = 1 - RMSE_forecast / RMSE_smart-persistence, both over the pairs that have a baseline,
exactly as in lead_metrics.csv. A resampling unit is one UTC calendar day of the valid time; all stations,
hours and issue runs of that day stay together. Days are drawn with replacement from the days present in
the group being scored (a window, or a model). Percentile 95 % intervals (2.5 and 97.5 %).
"""
import argparse, os
import numpy as np
import pandas as pd

def skill_from_sums(se_f, se_b, n):
    return 1.0 - np.sqrt(se_f / n) / np.sqrt(se_b / n)

def boot(g, reps, rng):
    """g: pairs of one group. Returns point skill, lo, hi, n_days, n, and the share of replicates below zero."""
    g = g.dropna(subset=["ghi_base"])
    ef = (g.ghi_f - g.obs) ** 2
    eb = (g.ghi_base - g.obs) ** 2
    day = g.valid_date.astype(str).values
    udays = np.unique(day)
    # per-day sums
    sf = pd.Series(ef.values).groupby(day).sum().reindex(udays).values
    sb = pd.Series(eb.values).groupby(day).sum().reindex(udays).values
    nn = pd.Series(np.ones(len(g))).groupby(day).sum().reindex(udays).values
    point = skill_from_sums(sf.sum(), sb.sum(), nn.sum())
    k = len(udays)
    idx = rng.integers(0, k, size=(reps, k))
    S = skill_from_sums(sf[idx].sum(1), sb[idx].sum(1), nn[idx].sum(1))
    lo, hi = np.percentile(S, [2.5, 97.5])
    return dict(skill=point, lo=lo, hi=hi, n=int(nn.sum()), n_days=k, share_below_0=float((S < 0).mean()),
                boot_median=float(np.median(S)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = pd.read_csv(a.paired)
    rng = np.random.default_rng(a.seed)
    rows = []
    for model, g in p.groupby("model"):
        r = boot(g, a.reps, rng); r.update(model=model, spacing_h="all", window="pooled"); rows.append(r)
    order = ["[0, 12)", "[12, 24)", "[24, 36)", "[36, 48)", "[48, 72)", "[72, 96)", "[96, 120)", "[120, 144)",
             "[144, 168)", "[168, 240)", "[240, 241)"]
    for (model, win, lb), g in p.groupby(["model", "win_min", "lead_bin"]):
        r = boot(g, a.reps, rng); r.update(model=model, spacing_h=win / 60, window=lb); rows.append(r)
    d = pd.DataFrame(rows)
    d["unreliable_le6_days"] = d.n_days <= 6
    d["interval_includes_zero"] = (d.lo <= 0) & (d.hi >= 0)
    d["width"] = d.hi - d.lo
    d = d[["model", "spacing_h", "window", "n", "n_days", "skill", "lo", "hi", "width", "share_below_0",
           "interval_includes_zero", "unreliable_le6_days", "boot_median"]]
    d.to_csv(os.path.join(a.out, "a1_skill_intervals.csv"), index=False)
    print(d.round(3).to_string(index=False))

if __name__ == "__main__":
    main()
