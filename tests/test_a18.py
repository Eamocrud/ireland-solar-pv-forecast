"""A18: small automated test suite for the pv forecasting application and its verification code.

Run from the repository root: python3 -m pytest -q tests
The tests load backend/main.py, evaluation/evaluate_forecasts.py and evaluation/evaluate_map.py unchanged (other paths can be given with the
environment variables A18_MAIN, A18_EVAL and A18_MAP) and use synthetic inputs only (no network, no archive data).
"""
import gzip
import importlib.util
import os
import re
import sys
import types
import datetime as dt

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAIN = os.environ.get("A18_MAIN", os.path.join(ROOT, "backend", "main.py"))
EVAL = os.environ.get("A18_EVAL", os.path.join(ROOT, "evaluation", "evaluate_forecasts.py"))
MAP = os.environ.get("A18_MAP", os.path.join(ROOT, "evaluation", "evaluate_map.py"))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def app():
    return _load(MAIN, "a18_main")


@pytest.fixture(scope="module")
def ef():
    return _load(EVAL, "a18_eval")


@pytest.fixture(scope="module")
def em():
    return _load(MAP, "a18_map")


@pytest.fixture(scope="module")
def loc(app):
    return app.pvlib.location.Location(53.2707, -9.0568, tz="UTC", altitude=0)


def _rows(end_times, ghi, hours):
    n = len(end_times)
    return pd.DataFrame({"datetime": pd.DatetimeIndex(end_times), "globalRadiation": ghi,
                         "temperature": [10.0] * n, "windSpeed": [3.0] * n, "interval_hours": hours})


# ------------------------------------------------------------------ constants
def test_documented_constants(app, em):
    assert app.SUBSTEP_MINUTES == 10
    assert app.MAX_WINDOW_KT == 1.6
    assert app.MAX_INTERVAL_HOURS == 6.0
    assert em.MAX_KT == 1.3
    assert em.MIN_ELEV == 10.0
    assert app.TEMP_COEFF_PER_C == -0.004


# ------------------------------------------------------------------ interval disaggregation
@pytest.mark.parametrize("end,hours,ghi", [
    ("2026-10-12 13:00", 1.0, 300.0),
    ("2026-10-12 14:00", 3.0, 250.0),
    ("2026-10-12 15:00", 6.0, 180.0),
])
def test_interval_mean_preserved_on_horizontal_plane(app, loc, end, hours, ghi):
    """On a horizontal plane the mean plane irradiance over the interval equals the API interval mean."""
    df = _rows([pd.Timestamp(end, tz="UTC")], [ghi], [hours])
    out = app._power_preceding(df, loc, 0, 180, 4.0, 1.0)
    assert out["poa_wm2"].iloc[0] == pytest.approx(ghi, rel=0.015)


def test_night_interval_is_zero_and_finite(app, loc):
    df = _rows([pd.Timestamp("2026-10-12 03:00", tz="UTC")], [0.0], [3.0])
    out = app._power_preceding(df, loc, 35, 180, 4.0, 0.86)
    assert out["dc_power_w"].iloc[0] == 0.0
    assert np.isfinite(out[["poa_wm2", "cell_temp_c"]].to_numpy()).all()


def test_night_value_from_api_is_ignored(app, loc):
    """A non-zero API value where the clear-sky mean is ~0 must not produce power (kt set to 0)."""
    df = _rows([pd.Timestamp("2026-10-12 02:00", tz="UTC")], [50.0], [1.0])
    out = app._power_preceding(df, loc, 35, 180, 4.0, 0.86)
    assert out["dc_power_w"].iloc[0] == 0.0


def test_midpoint_timestamp_of_returned_interval(app, loc):
    ends = [pd.Timestamp("2026-10-12 12:00", tz="UTC"), pd.Timestamp("2026-10-12 15:00", tz="UTC")]
    out = app._power_preceding(_rows(ends, [300.0, 200.0], [1.0, 3.0]), loc, 35, 180, 4.0, 0.86)
    assert list(out["datetime"]) == [pd.Timestamp("2026-10-12 11:30", tz="UTC"), pd.Timestamp("2026-10-12 13:30", tz="UTC")]


def test_clearness_cap_limits_output(app, loc):
    """An API value far above clear sky is limited to kt = MAX_WINDOW_KT times the clear-sky mean."""
    end = pd.Timestamp("2026-10-12 13:00", tz="UTC")
    mids = end - pd.Timedelta(minutes=60) + pd.Timedelta(minutes=10) * np.arange(6) + pd.Timedelta(minutes=5)
    cs_mean = float(loc.get_clearsky(pd.DatetimeIndex(mids), model="ineichen")["ghi"].mean())
    huge = app._power_preceding(_rows([end], [5000.0], [1.0]), loc, 35, 180, 4.0, 0.86)
    at_cap = app._power_preceding(_rows([end], [app.MAX_WINDOW_KT * cs_mean], [1.0]), loc, 35, 180, 4.0, 0.86)
    assert huge["dc_power_w"].iloc[0] == pytest.approx(at_cap["dc_power_w"].iloc[0], rel=1e-9)


def test_energy_increases_with_irradiance(app, loc):
    end = pd.Timestamp("2026-10-12 13:00", tz="UTC")
    lo = app._power_preceding(_rows([end], [100.0], [1.0]), loc, 35, 180, 4.0, 0.86)["dc_power_w"].iloc[0]
    hi = app._power_preceding(_rows([end], [300.0], [1.0]), loc, 35, 180, 4.0, 0.86)["dc_power_w"].iloc[0]
    assert hi > lo > 0


# ------------------------------------------------------------------ row spacing in the API reader
def _xml(stamps, ghi=200.0):
    body = "".join(
        f'<time from="{s}" to="{s}"><location latitude="53.0" longitude="-9.0"><temperature value="10.0"/>'
        f'<windSpeed mps="4.0"/><globalRadiation value="{ghi}"/></location></time>' for s in stamps)
    return f"<weatherdata><product>{body}</product></weatherdata>"


def _patch_get(app, monkeypatch, text):
    resp = types.SimpleNamespace(status_code=200, text=text)
    monkeypatch.setattr(app.requests, "get", lambda *a, **k: resp)


def test_row_spacing_mixed_resolutions(app, monkeypatch):
    stamps = ["2026-10-12T00:00:00Z", "2026-10-12T01:00:00Z", "2026-10-12T02:00:00Z",
              "2026-10-12T05:00:00Z", "2026-10-12T08:00:00Z", "2026-10-12T14:00:00Z"]
    _patch_get(app, monkeypatch, _xml(stamps))
    df = app.fetch_forecast_rows(53.0, -9.0)
    assert list(df["interval_hours"]) == [1.0, 1.0, 1.0, 3.0, 3.0, 6.0]


def test_row_spacing_clipped_to_documented_maximum(app, monkeypatch):
    _patch_get(app, monkeypatch, _xml(["2026-10-12T00:00:00Z", "2026-10-12T12:00:00Z"]))
    df = app.fetch_forecast_rows(53.0, -9.0)
    assert df["interval_hours"].max() == app.MAX_INTERVAL_HOURS


def test_duplicate_stamps_removed_and_sorted(app, monkeypatch):
    stamps = ["2026-10-12T02:00:00Z", "2026-10-12T01:00:00Z", "2026-10-12T01:00:00Z", "2026-10-12T00:00:00Z"]
    _patch_get(app, monkeypatch, _xml(stamps))
    df = app.fetch_forecast_rows(53.0, -9.0)
    assert len(df) == 3
    assert df["datetime"].is_monotonic_increasing


def test_interval_entries_without_instant_are_ignored(app, monkeypatch):
    text = ('<weatherdata><product><time from="2026-10-12T00:00:00Z" to="2026-10-12T01:00:00Z"><location>'
            '<precipitation value="0.1"/></location></time>' + _xml(["2026-10-12T00:00:00Z", "2026-10-12T01:00:00Z"])[len("<weatherdata><product>"):])
    _patch_get(app, monkeypatch, text)
    assert len(app.fetch_forecast_rows(53.0, -9.0)) == 2


def test_hourly_rows_across_clock_change_have_unit_spacing(app, monkeypatch):
    """Irish clocks go back at 01:00 UTC on 25 Oct 2026; UTC stamps remain evenly spaced."""
    stamps = ["2026-10-24T22:00:00Z", "2026-10-24T23:00:00Z"] + [f"2026-10-25T{h:02d}:00:00Z" for h in range(0, 4)]
    _patch_get(app, monkeypatch, _xml(stamps))
    df = app.fetch_forecast_rows(53.0, -9.0)
    assert set(df["interval_hours"]) == {1.0}
    assert len(df) == 6


def test_empty_response_raises(app, monkeypatch):
    _patch_get(app, monkeypatch, "<weatherdata><product></product></weatherdata>")
    with pytest.raises(Exception):
        app.fetch_forecast_rows(53.0, -9.0)


# ------------------------------------------------------------------ verification: lead windows and time stamps
def _write_forecast(tmp_path, created, termin, frm, to, entries):
    body = "".join(f'<time from="{s}" to="{s}"><location altitude="5"><globalRadiation value="{g}"/>'
                   f'<cloudiness percent="50"/></location></time>' for s, g in entries)
    xml = (f'<weatherdata created="{created}"><product><model name="ecmwf" termin="{termin}" from="{frm}" to="{to}"/>'
           f'{body}</product></weatherdata>')
    path = tmp_path / "f.xml.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(xml)
    return str(path)


def test_longest_lead_of_240_h_is_kept_by_the_lead_bins(ef):
    src = open(EVAL, encoding="utf-8").read()
    edges = eval(re.search(r'pd\.cut\(paired\["lead_h"\], (\[[^\]]+\])', src).group(1))
    assert edges[-2:] == [240, 241]
    binned = pd.cut(pd.Series([0.5, 11.99, 12.0, 168.0, 239.0, 240.0]), edges, right=False)
    assert not binned.isna().any()
    assert str(binned.iloc[-1]) == "[240, 241)"


def test_lead_of_zero_or_negative_is_outside_the_bins(ef):
    src = open(EVAL, encoding="utf-8").read()
    edges = eval(re.search(r'pd\.cut\(paired\["lead_h"\], (\[[^\]]+\])', src).group(1))
    binned = pd.cut(pd.Series([-1.0]), edges, right=False)
    assert binned.isna().all()


def test_parse_forecast_lead_and_spacing(ef, tmp_path):
    termin = "2026-10-12T00:00:00Z"
    entries = [("2026-10-12T06:00:00Z", 100.0), ("2026-10-12T12:00:00Z", 300.0), ("2026-10-22T00:00:00Z", 0.0)]
    p = _write_forecast(tmp_path, "2026-10-12T09:11:00Z", termin, "2026-10-12T06:00:00Z", "2026-10-22T00:00:00Z", entries)
    df, alt = ef.parse_forecast_file(p)
    assert alt == 5.0
    assert list(df["lead_h"]) == [6.0, 12.0, 240.0]
    assert list(df["spacing_h"].iloc[1:]) == [6.0, 228.0]
    assert (df["model"] == "ecmwf").all()


def test_parse_forecast_converts_offsets_to_utc_across_clock_change(ef, tmp_path):
    """Stamps written in Irish summer time (+01:00) before the change and UTC after it map to evenly spaced UTC times."""
    entries = [("2026-10-25T00:00:00+01:00", 0.0), ("2026-10-25T01:00:00+01:00", 0.0),
               ("2026-10-25T01:00:00+00:00", 0.0), ("2026-10-25T02:00:00+00:00", 0.0)]
    p = _write_forecast(tmp_path, "2026-10-24T20:00:00+01:00", "2026-10-24T18:00:00Z",
                        "2026-10-24T23:00:00Z", "2026-10-25T05:00:00Z", entries)
    df, _ = ef.parse_forecast_file(p)
    # 00:00+01:00 = 23:00Z, 01:00+01:00 = 00:00Z, 01:00+00:00 = 01:00Z (the repeated local hour), 02:00Z
    assert list(df["valid"]) == [pd.Timestamp("2026-10-24 23:00"), pd.Timestamp("2026-10-25 00:00"),
                                 pd.Timestamp("2026-10-25 01:00"), pd.Timestamp("2026-10-25 02:00")]
    assert df["valid"].dt.tz is None
    assert set(df["spacing_h"].iloc[1:]) == {1.0}


# ------------------------------------------------------------------ observation windows
def _minutes(start, n, values):
    idx = pd.date_range(start, periods=n, freq="1min")
    return pd.Series(values, index=idx, dtype=float)


def test_preceding_window_covers_the_hour_ending_at_the_stamp(ef):
    s = _minutes("2026-10-12 11:01", 180, np.arange(180.0))       # stamps 11:01 ... 14:00 (end of each minute)
    t = pd.DatetimeIndex([pd.Timestamp("2026-10-12 13:00")])
    got = ef.window_mean(s, t, 60, "preceding")[0]
    expected = s.loc["2026-10-12 12:01":"2026-10-12 13:00"].mean()
    assert got == pytest.approx(expected)


def test_following_and_centred_windows_are_offset(ef):
    s = _minutes("2026-10-12 11:01", 240, np.arange(240.0))
    t = pd.DatetimeIndex([pd.Timestamp("2026-10-12 13:00")])
    fol = ef.window_mean(s, t, 60, "following")[0]
    cen = ef.window_mean(s, t, 60, "centred")[0]
    assert fol == pytest.approx(s.loc["2026-10-12 13:01":"2026-10-12 14:00"].mean())
    assert cen == pytest.approx(s.loc["2026-10-12 12:31":"2026-10-12 13:30"].mean())


def test_window_needs_ninety_percent_of_minutes(ef):
    vals = np.ones(120)
    vals[70:76] = np.nan            # 6 missing minutes inside the hour ending 13:00 -> 54 of 60 present
    s = _minutes("2026-10-12 11:01", 120, vals)
    t = pd.DatetimeIndex([pd.Timestamp("2026-10-12 13:00")])
    assert not np.isnan(ef.window_mean(s, t, 60, "preceding")[0])
    vals[76] = np.nan               # 7 missing -> below 90 %
    s = _minutes("2026-10-12 11:01", 120, vals)
    assert np.isnan(ef.window_mean(s, t, 60, "preceding")[0])


def test_unknown_convention_raises(ef):
    with pytest.raises(ValueError):
        ef.window_mean(_minutes("2026-10-12 11:01", 120, 1.0), pd.DatetimeIndex([pd.Timestamp("2026-10-12 12:00")]), 60, "bogus")


def test_metrics_values_and_empty_input(ef):
    m = ef.metrics([1.0, -1.0, 3.0], [10.0, 10.0, 10.0])
    assert m["n"] == 3
    assert m["MBE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(np.sqrt(11 / 3))
    assert ef.metrics([np.nan], [1.0]) == {"n": 0}


# ------------------------------------------------------------------ smart-persistence baseline
def _clearsky_frame(ef, date):
    sid = next(iter(ef.STATIONS))
    name, lat, lon = ef.STATIONS[sid]
    return ef.clearsky_minutes(pd.Timestamp(date) - pd.Timedelta(days=1), pd.Timestamp(date) + pd.Timedelta(days=1), {})[sid]


def test_baseline_uses_previous_utc_day_and_recovers_constant_index(ef):
    cs = _clearsky_frame(ef, "2026-10-12")
    obs = 0.5 * cs["cs"]
    assert ef.baseline_kt(obs, cs, pd.Timestamp("2026-10-12")) == pytest.approx(0.5)


def test_baseline_not_available_when_previous_day_incomplete(ef):
    cs = _clearsky_frame(ef, "2026-10-12")
    obs = 0.5 * cs["cs"]
    day = cs.loc["2026-10-11 00:00":"2026-10-11 23:59"]
    daylight = day.index[day["zen"] < ef.ZENITH_MAX]
    obs = obs.copy()
    obs.loc[daylight[: int(0.15 * len(daylight))]] = np.nan          # 15 % of daylight minutes missing
    assert np.isnan(ef.baseline_kt(obs, cs, pd.Timestamp("2026-10-12")))


def test_baseline_ignores_the_issue_day_itself(ef):
    cs = _clearsky_frame(ef, "2026-10-12")
    obs = 0.5 * cs["cs"]
    obs.loc["2026-10-12 00:00":] = 0.9 * cs["cs"].loc["2026-10-12 00:00":]
    assert ef.baseline_kt(obs, cs, pd.Timestamp("2026-10-12")) == pytest.approx(0.5)


# ------------------------------------------------------------------ national map clear-sky index recipe
@pytest.fixture(scope="module")
def day_cs(em):
    return em.day_clearsky(53.0, -8.0, dt.date(2026, 10, 12))


def _entry(cs, hour, factor):
    t = pd.Timestamp(f"2026-10-12 {hour:02d}:00", tz="UTC")
    return (t, float(factor * cs.loc[t]))


def test_kt_entries_keeps_normal_values(em, day_cs):
    cs, el = day_cs
    kts, times, (n_sun, n_cs, n_cap) = em.kt_entries([_entry(cs, 12, 0.6)], dt.date(2026, 10, 12), cs, el)
    assert kts == [pytest.approx(0.6)]
    assert (n_sun, n_cs, n_cap) == (0, 0, 0)


def test_kt_entries_discards_values_above_cap(em, day_cs):
    cs, el = day_cs
    kts, _, (n_sun, n_cs, n_cap) = em.kt_entries([_entry(cs, 12, 1.31), _entry(cs, 11, 1.29)], dt.date(2026, 10, 12), cs, el)
    assert len(kts) == 1 and kts[0] == pytest.approx(1.29)
    assert n_cap == 1


def test_kt_entries_discards_low_sun(em, day_cs):
    cs, el = day_cs
    t = pd.Timestamp("2026-10-12 07:00", tz="UTC")
    assert el.loc[t] < em.MIN_ELEV
    kts, _, (n_sun, _, _) = em.kt_entries([(t, 20.0)], dt.date(2026, 10, 12), cs, el)
    assert kts == [] and n_sun == 1


def test_kt_entries_ignores_other_dates(em, day_cs):
    cs, el = day_cs
    t = pd.Timestamp("2026-10-13 12:00", tz="UTC")
    kts, _, counts = em.kt_entries([(t, 300.0)], dt.date(2026, 10, 12), cs, el)
    assert kts == [] and counts == (0, 0, 0)


def test_kt_entries_interval_mean_denominator_differs_from_timestamp(em, day_cs):
    cs, el = day_cs
    e = [_entry(cs, 9, 0.8)]
    a, _, _ = em.kt_entries(e, dt.date(2026, 10, 12), cs, el, interval_mean=False)
    b, _, _ = em.kt_entries(e, dt.date(2026, 10, 12), cs, el, interval_mean=True)
    assert a[0] == pytest.approx(0.8)
    assert b[0] > a[0]            # morning: clear sky rising, so the hour-mean denominator is smaller


# ------------------------------------------------------------------ kriging and interpolation helpers
def test_idw_and_nearest_recover_data_at_nodes(em):
    lon = np.array([-9.0, -8.0, -7.0]); lat = np.array([53.0, 53.0, 53.0]); kt = np.array([0.2, 0.5, 0.9])
    assert em.nearest(lon, lat, kt, -8.0, 53.0) == pytest.approx(0.5)
    assert em.idw(lon, lat, kt, -7.0, 53.0) == pytest.approx(0.9, abs=1e-6)


def test_idw_is_between_the_neighbouring_values(em):
    lon = np.array([-9.0, -7.0]); lat = np.array([53.0, 53.0]); kt = np.array([0.2, 0.8])
    v = em.idw(lon, lat, kt, -8.0, 53.0)
    assert 0.2 < v < 0.8


def test_kriging_returns_finite_values_at_query_points(em):
    rng = np.random.default_rng(1)
    lon = rng.uniform(-9.5, -6.0, 15); lat = rng.uniform(52.0, 54.5, 15); kt = rng.uniform(0.2, 0.9, 15)
    z = em.krige_points(lon, lat, kt, lon[:3], lat[:3])
    assert z.shape == (3,) and np.all(np.isfinite(z))


def test_kriging_constant_field_returns_the_constant(em):
    lon = np.array([-9.0, -8.0, -7.0, -8.0]); lat = np.array([53.0, 54.0, 53.0, 52.0]); kt = np.full(4, 0.6)
    z = em.krige_points(lon, lat, kt, np.array([-8.0]), np.array([53.0]))
    assert z[0] == pytest.approx(0.6)


def test_kriging_in_projected_coordinates_runs(em):
    rng = np.random.default_rng(2)
    lon = rng.uniform(-9.5, -6.0, 12); lat = rng.uniform(52.0, 54.5, 12); kt = rng.uniform(0.2, 0.9, 12)
    z = em.krige_points(lon, lat, kt, lon[:2], lat[:2], projected=True)
    assert np.all(np.isfinite(z))
