# main.py — PV Forecast API

import os
import requests
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import pvlib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderServiceError

# --- Configuration ---
# What does the API's "globalRadiation" value represent? Met Éireann's API notes do
# not document this field. Evidence from the data (see project notes) indicates it is
# NOT an instantaneous value but a mean over the interval ENDING at the timestamp:
#   "preceding"     mean over the interval ending at the timestamp (default)
#   "instantaneous" value at the timestamp (the original behaviour)
# The convention matters most for east/west-facing arrays (daily-energy errors of
# roughly 15-35% if it is wrong) and for winter. Set RADIATION_CONVENTION=instantaneous
# to restore the original behaviour without a code change.
RADIATION_CONVENTION = os.environ.get("RADIATION_CONVENTION", "preceding").strip().lower()
SUBSTEP_MINUTES = 10        # resolution used to disaggregate an averaged interval
MAX_INTERVAL_HOURS = 6.0    # longest row spacing the API is documented to return
MAX_WINDOW_KT = 1.6         # guard against a degenerate ratio in near-dark windows

# --- Cell temperature and temperature derating ---
# Cell temperature: Ayompe et al. (2010), "Validated real-time energy models for
# small-scale grid-connected PV-systems", Energy 35, Eq. 4, fitted on a full year of
# 30-min measured data from a Dublin rooftop system:
#   Tc = a + b*Gm + c*Ta + d*Vw   (Gm = in-plane/POA irradiance W/m2, Ta in C, Vw in m/s)
# Chosen over the paper's own paired efficiency function (their Eq. 19, 7 parameters
# fitted to their specific Sanyo HIT module) in favour of the standard single-coefficient
# derating below, which is far less tied to one non-standard module.
# Signs: the paper gives a = -1.987 and d = -0.097 (minus signs are lost in plain-text extraction
# of the PDF; corrected 16 Oct 2026 after checking the PDF). Wind cools the module.
AYOMPE_TC_A, AYOMPE_TC_B, AYOMPE_TC_C, AYOMPE_TC_D = -1.987, 0.02, 1.102, -0.097

# Power temperature coefficient: -0.4 %/C, the low (i.e. more modern, "premium") end of
# the 0.4-0.65 %/C range Liu et al. (2026, Applied Thermal Engineering 291) report as
# typical for commercial c-Si modules; NOCT/PVWatts-convention reference of 25 C.
TEMP_COEFF_PER_C = -0.004
TEMP_REFERENCE_C = 25.0

# Default wind speed if the API omits the field for a row (rare) -- a conservative,
# still-air-ish assumption so a missing value doesn't accidentally UNDER-state Tc.
DEFAULT_WIND_SPEED_MS = 1.0

# --- App setup ---
app = FastAPI(title="PV Forecast API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic input validation model ---
class ForecastRequest(BaseModel):
    lat: float = Field(..., ge=51.3, le=55.5, description="Latitude (Ireland bounds)")
    lon: float = Field(..., ge=-10.7, le=-5.5, description="Longitude (Ireland bounds)")
    capacity_kw: float = Field(4.0, gt=0, le=100, description="System capacity in kW")
    tilt: float = Field(35.0, ge=0, le=90, description="Panel tilt in degrees")
    azimuth: float = Field(180.0, ge=0, le=360, description="Panel azimuth in degrees")
    performance_ratio: float = Field(
        0.86, ge=0.5, le=1.0,
        description=("Non-thermal system losses (inverter/wiring/soiling/shading/mismatch/"
                     "degradation/availability). Temperature is modelled separately, so this "
                     "should NOT include a thermal derate."),
    )
    altitude: float = Field(0.0, ge=0, le=1000, description="Site altitude in metres")


# --- Met Éireann fetch ---
def fetch_forecast_rows(lat, lon):
    """
    Fetch the WDB point forecast and return one row per point-in-time entry
    (from == to), sorted, de-duplicated, with an 'interval_hours' column giving
    the spacing to the previous row. The API mixes models: HARMONIE (hourly), then
    ECMWF hourly / 3-hourly / 6-hourly, so spacing must never be assumed to be 1 h.
    """
    url = f"http://openaccess.pf.api.met.ie/metno-wdb2ts/locationforecast?lat={lat};long={lon}"
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        raise ConnectionError(f"Met Éireann API request failed with status {response.status_code}")

    root = ET.fromstring(response.text)
    records = []
    for time_el in root.iter('time'):
        if time_el.attrib.get('from') != time_el.attrib.get('to'):
            continue
        loc = time_el.find('location')
        if loc is None:
            continue
        record = {'datetime': time_el.attrib.get('from')}
        for child in loc:
            value = child.attrib.get('value') or child.attrib.get('percent') or child.attrib.get('mps')
            if value:
                record[child.tag] = float(value)
        records.append(record)

    df = pd.DataFrame(records)
    if df.empty or 'globalRadiation' not in df.columns:
        raise RuntimeError("Met Éireann response contained no usable radiation data")

    df['datetime'] = pd.to_datetime(df['datetime'])
    df = (df.dropna(subset=['globalRadiation'])
            .drop_duplicates('datetime')
            .sort_values('datetime')
            .reset_index(drop=True))
    if df.empty:
        raise RuntimeError("Met Éireann response contained no usable radiation data")

    spacing = df['datetime'].diff().dt.total_seconds() / 3600
    spacing.iloc[0] = spacing.iloc[1] if len(df) > 1 else 1.0
    df['interval_hours'] = spacing.clip(lower=0.25, upper=MAX_INTERVAL_HOURS)
    return df


# --- PV model ---
def cell_temperature_c(poa_global, ambient_temp_c, wind_speed_ms):
    """
    Cell temperature (deg C) via Ayompe et al. (2010) Eq. 4 -- see AYOMPE_TC_* constants.
    Fitted on a Dublin rooftop system, so this is the closest Irish-validated correlation
    available, though it was calibrated on one specific (non-standard) module; treat as
    a reasonable estimate, not a precise prediction for an arbitrary panel.

    Ayompe's coefficients were fitted on a monitored system's PRODUCTION data, so almost
    certainly only over daylight hours -- applying the formula at zero irradiance is an
    extrapolation outside where it was ever validated, and it doesn't reduce to Tc = Ta
    there (the ambient-temperature coefficient isn't constrained to 1). At G=0, report
    cell temperature as equal to ambient instead. This has no effect on dc_power_w
    (already zero from the irradiance term), only on the exposed cell_temp_c value.
    """
    poa = poa_global.clip(lower=0).fillna(0)
    raw = (AYOMPE_TC_A + AYOMPE_TC_B * poa + AYOMPE_TC_C * ambient_temp_c + AYOMPE_TC_D * wind_speed_ms)
    return pd.Series(np.where(poa <= 0, ambient_temp_c, raw), index=poa_global.index)


def temperature_derate(cell_temp_c):
    """
    Linear power derating relative to the 25 C reference, using a single temperature
    coefficient (TEMP_COEFF_PER_C) -- the standard PVWatts/pvlib-convention approach.
    Clipped at 0 so a pathological Tc can't flip the sign of the output.
    """
    factor = 1 + TEMP_COEFF_PER_C * (cell_temp_c - TEMP_REFERENCE_C)
    return factor.clip(lower=0)


def _dc_power(poa_global, capacity_kw, performance_ratio, temp_derate):
    """
    DC power (W) = (POA irradiance / 1000 W/m2) x rated capacity x performance_ratio x temp_derate.

    capacity_kw is the array's RATED DC capacity (kWp, i.e. output at 1000 W/m2), which
    already includes module efficiency, so module efficiency must NOT be applied again.
    (An earlier version multiplied by a 0.18 'panel efficiency' here, which made every
    output roughly 4-6x too low.) performance_ratio now covers only the NON-thermal
    losses (inverter/wiring/soiling/shading/mismatch/etc, ~0.86 default -- see
    PERFORMANCE_RATIO docstring); temperature is applied separately via temp_derate,
    computed from cell_temperature_c() + temperature_derate() above.
    """
    return (poa_global.clip(lower=0).fillna(0) / 1000) * capacity_kw * performance_ratio * temp_derate * 1000


def _transpose(ghi, zenith, azimuth, times, surface_tilt, surface_azimuth):
    """GHI -> plane-of-array via Erbs decomposition (same method as the original)."""
    dni_dhi = pvlib.irradiance.erbs(ghi, zenith, times)
    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=surface_tilt,
        surface_azimuth=surface_azimuth,
        solar_zenith=zenith,
        solar_azimuth=azimuth,
        dni=dni_dhi['dni'].fillna(0),
        ghi=ghi,
        dhi=dni_dhi['dhi'].fillna(0),
    )
    return poa['poa_global']


def _power_instantaneous(df, location, tilt, azimuth, capacity_kw, performance_ratio):
    """Original behaviour: treat each value as the irradiance at the timestamp."""
    times = pd.DatetimeIndex(df['datetime'])
    sp = location.get_solarposition(times)
    ghi = pd.Series(df['globalRadiation'].values, index=times)
    poa = _transpose(ghi, sp['zenith'], sp['azimuth'], times, tilt, azimuth)

    ambient = pd.Series(df['temperature'].values, index=times) if 'temperature' in df else pd.Series(TEMP_REFERENCE_C, index=times)
    wind = pd.Series(df['windSpeed'].values, index=times) if 'windSpeed' in df else pd.Series(DEFAULT_WIND_SPEED_MS, index=times)
    tc = cell_temperature_c(poa, ambient.fillna(TEMP_REFERENCE_C), wind.fillna(DEFAULT_WIND_SPEED_MS))
    derate = temperature_derate(tc)

    out = pd.DataFrame({
        'datetime': df['datetime'].values,
        'poa_wm2': poa.values,
        'cell_temp_c': tc.values,
        'dc_power_w': _dc_power(poa, capacity_kw, performance_ratio, derate).values,
    })
    out['datetime'] = pd.to_datetime(out['datetime'], utc=True)
    return out


def _power_preceding(df, location, tilt, azimuth, capacity_kw, performance_ratio):
    """
    Treat each value as the mean over the interval ENDING at the timestamp.

    The interval is disaggregated into 10-minute sub-steps by holding the clear-sky
    index constant across it (kt = API mean / clear-sky mean over the same interval,
    sub-step GHI = kt x clear-sky GHI). This preserves the API's mean exactly, puts
    the sun in the right place for each sub-step, and works for any spacing (1/3/6 h).
    Returns the MEAN power over each interval, timestamped at its midpoint.
    """
    pieces = []
    for i, (t, hours) in enumerate(zip(df['datetime'], df['interval_hours'])):
        window_min = hours * 60.0
        n = max(1, int(np.ceil(window_min / SUBSTEP_MINUTES)))
        step = pd.Timedelta(minutes=window_min / n)
        mids = t - pd.Timedelta(minutes=window_min) + step * np.arange(n) + step / 2
        pieces.append(pd.DataFrame({'row': i, 'time': mids}))
    sub = pd.concat(pieces, ignore_index=True)
    times = pd.DatetimeIndex(sub['time'])

    cs = location.get_clearsky(times, model='ineichen')['ghi'].values
    sub['cs'] = cs
    cs_mean = sub.groupby('row')['cs'].transform('mean').values
    api_ghi = df['globalRadiation'].values[sub['row'].values]
    kt = np.where(cs_mean > 1.0, np.minimum(api_ghi / np.maximum(cs_mean, 1e-9), MAX_WINDOW_KT), 0.0)
    ghi = pd.Series(kt * cs, index=times)

    sp = location.get_solarposition(times)
    poa = _transpose(ghi, sp['zenith'], sp['azimuth'], times, tilt, azimuth)
    sub['poa'] = poa.clip(lower=0).fillna(0).values

    # Ambient temperature and wind speed aren't disaggregated like radiation -- there's
    # no evidence (unlike globalRadiation) that they're interval means rather than
    # already-representative values, so each row's reported value is simply held
    # constant across that row's own sub-steps.
    ambient_row = df['temperature'].fillna(TEMP_REFERENCE_C).values if 'temperature' in df else np.full(len(df), TEMP_REFERENCE_C)
    wind_row = df['windSpeed'].fillna(DEFAULT_WIND_SPEED_MS).values if 'windSpeed' in df else np.full(len(df), DEFAULT_WIND_SPEED_MS)
    sub['ambient'] = ambient_row[sub['row'].values]
    sub['wind'] = wind_row[sub['row'].values]

    tc = cell_temperature_c(poa, pd.Series(sub['ambient'].values, index=times), pd.Series(sub['wind'].values, index=times))
    derate = temperature_derate(tc)
    sub['tc'] = tc.values
    sub['p'] = _dc_power(poa, capacity_kw, performance_ratio, derate).values

    per_row = sub.groupby('row')[['poa', 'p', 'tc']].mean()
    midpoints = df['datetime'] - pd.to_timedelta(df['interval_hours'] * 30, unit='m')  # end - half interval
    return pd.DataFrame({
        'datetime': midpoints.values,
        'poa_wm2': per_row['poa'].values,
        'cell_temp_c': per_row['tc'].values,
        'dc_power_w': per_row['p'].values,
    }).assign(datetime=lambda d: pd.to_datetime(d['datetime'], utc=True))


def get_pv_forecast(lat, lon, system_capacity_kw=4.0, surface_tilt=35,
                    surface_azimuth=180, performance_ratio=0.86, altitude=0):
    """
    Fetch the Met Éireann forecast for a location and return PV power estimates.

    Each output row carries the mean DC power over the interval it describes and its
    length ('interval_hours'), so energy can be integrated correctly across the
    hourly / 3-hourly / 6-hourly parts of the forecast.
    """
    rows = fetch_forecast_rows(lat, lon)
    location = pvlib.location.Location(lat, lon, tz='UTC', altitude=altitude)

    if RADIATION_CONVENTION == 'instantaneous':
        power = _power_instantaneous(rows, location, surface_tilt, surface_azimuth,
                                     system_capacity_kw, performance_ratio)
    else:
        power = _power_preceding(rows, location, surface_tilt, surface_azimuth,
                                 system_capacity_kw, performance_ratio)

    out = pd.DataFrame({
        'datetime': power['datetime'],
        'valid_end': rows['datetime'],
        'interval_hours': rows['interval_hours'],
        'ghi': rows['globalRadiation'],
        'temperature_c': rows['temperature'] if 'temperature' in rows else np.nan,
        'cloudiness_pct': rows['cloudiness'] if 'cloudiness' in rows else np.nan,
        'poa_wm2': power['poa_wm2'],
        'cell_temp_c': power['cell_temp_c'],
        'dc_power_w': power['dc_power_w'],
    })
    return out


def build_payload(df):
    """Shared response construction for both endpoints."""
    d = df.copy()
    # Energy per interval = mean power x interval length. Assign each interval to the
    # calendar day of its midpoint (so the 00:00 entry belongs to the previous day).
    d['energy_kwh'] = d['dc_power_w'] * d['interval_hours'] / 1000
    d['date'] = d['datetime'].dt.date
    daily = d.groupby('date').agg(daily_kwh=('energy_kwh', 'sum'),
                                  hours_covered=('interval_hours', 'sum')).reset_index()
    daily['daily_kwh'] = daily['daily_kwh'].round(3)
    daily['hours_covered'] = daily['hours_covered'].round(2)
    daily['date'] = daily['date'].astype(str)

    cols = ['datetime', 'valid_end', 'interval_hours', 'ghi', 'temperature_c',
            'cloudiness_pct', 'poa_wm2', 'cell_temp_c', 'dc_power_w']
    hourly = d[cols].astype(object).where(d[cols].notna(), None)   # NaN is not valid JSON

    return {
        "hourly_forecast": hourly.to_dict(orient="records"),
        "daily_summary": daily[['date', 'daily_kwh', 'hours_covered']].to_dict(orient="records"),
        "method": {
            "radiation_convention": RADIATION_CONVENTION,
            "cell_temperature_model": "Ayompe et al. (2010), Energy 35, Eq. 4 (Dublin-fitted)",
            "temperature_coefficient_pct_per_c": TEMP_COEFF_PER_C * 100,
            "performance_ratio_scope": "non-thermal losses only; temperature modelled separately",
            "note": ("datetime is the midpoint of the interval each value describes; "
                     "valid_end is the API timestamp. Rows may be 1, 3 or 6 hours long."),
        },
    }


# --- Geocoding ---
def geocode_location(address: str):
    """
    Convert an address, place name, or Eircode to lat/lon.
    Returns (lat, lon, full_address) tuple or raises ValueError if not found.
    """
    geolocator = Nominatim(user_agent="pvforecasting.ie/1.0 (+https://pvforecasting.ie)")
    try:
        location = geolocator.geocode(f"{address}, Ireland", timeout=10)
        if location is None:
            raise ValueError(f"Location not found: {address}")
        lat, lon = location.latitude, location.longitude
        if not (51.3 <= lat <= 55.5) or not (-10.7 <= lon <= -5.5):
            raise ValueError(f"Location '{address}' is outside Ireland bounds")
        return lat, lon, location.address
    except GeocoderTimedOut:
        raise ConnectionError("Geocoding service timed out")
    except GeocoderServiceError as e:
        raise ConnectionError(f"Geocoding service error: {str(e)}")


def _run_forecast(lat, lon, capacity_kw, tilt, azimuth, performance_ratio, altitude):
    try:
        return get_pv_forecast(
            lat=lat, lon=lon,
            system_capacity_kw=capacity_kw,
            surface_tilt=tilt,
            surface_azimuth=azimuth,
            performance_ratio=performance_ratio,
            altitude=altitude
        )
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=f"Met Éireann API unavailable: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


# --- Endpoints ---
@app.get("/")
def root():
    return {"status": "PV Forecast API is running"}


@app.get("/forecast")
def forecast(
    lat: float, lon: float,
    capacity_kw: float = 4.0,
    tilt: float = 35.0,
    azimuth: float = 180.0,
    performance_ratio: float = 0.86,
    altitude: float = 0.0
):
    if not (51.3 <= lat <= 55.5):
        raise HTTPException(status_code=400, detail="Latitude out of Irish bounds (51.3 to 55.5)")
    if not (-10.7 <= lon <= -5.5):
        raise HTTPException(status_code=400, detail="Longitude out of Irish bounds (-10.7 to -5.5)")
    if not (0 < capacity_kw <= 100):
        raise HTTPException(status_code=400, detail="Capacity must be between 0 and 100 kW")
    if not (0.5 <= performance_ratio <= 1.0):
        raise HTTPException(status_code=400, detail="Performance ratio must be between 0.5 and 1.0")

    df = _run_forecast(lat, lon, capacity_kw, tilt, azimuth, performance_ratio, altitude)

    return {
        "location": {"lat": lat, "lon": lon, "altitude": altitude},
        "system": {
            "capacity_kw": capacity_kw,
            "tilt": tilt,
            "azimuth": azimuth,
            "performance_ratio": performance_ratio
        },
        **build_payload(df),
    }


@app.get("/forecast/address")
def forecast_by_address(
    address: str,
    capacity_kw: float = 4.0,
    tilt: float = 35.0,
    azimuth: float = 180.0,
    performance_ratio: float = 0.86,
    altitude: float = 0.0
):
    try:
        lat, lon, full_address = geocode_location(address)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))

    if not (0 < capacity_kw <= 100):
        raise HTTPException(status_code=400, detail="Capacity must be between 0 and 100 kW")
    if not (0.5 <= performance_ratio <= 1.0):
        raise HTTPException(status_code=400, detail="Performance ratio must be between 0.5 and 1.0")

    df = _run_forecast(lat, lon, capacity_kw, tilt, azimuth, performance_ratio, altitude)

    return {
        "location": {
            "input": address,
            "resolved": full_address,
            "lat": lat,
            "lon": lon,
            "altitude": altitude
        },
        "system": {
            "capacity_kw": capacity_kw,
            "tilt": tilt,
            "azimuth": azimuth,
            "performance_ratio": performance_ratio
        },
        **build_payload(df),
    }
