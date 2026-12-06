# raster.py — Ireland clear-sky index raster map generator
# Run on a schedule (2-3x daily) as a separate container.
#
# Pipeline: sample WDB API across a grid -> compute clear-sky index (kt)
# -> krige to a continuous surface -> mask to Ireland's land area ->
# render with detailed coastline + county borders -> save PNG.
#
# Expects these files to already exist in the working directory
# (produced once by prepare_boundaries.py, baked into the image):
#   mask_polygon.wkb, counties_display.geojson, hwm_display.geojson

import gzip
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xml.etree.ElementTree as ET
import pvlib
import geopandas as gpd
from shapely import wkb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- Configuration (env vars, with sensible defaults) ---
N_LAT = int(os.environ.get("N_LAT", "10"))
N_LON = int(os.environ.get("N_LON", "9"))
# Spaces the SAME total daily request volume (one run x 90 points = the previous
# three runs x 30 points) over a longer, gentler single burst rather than a
# fast one -- there's no reason to hurry now that nothing else is waiting on
# this finishing quickly.
REQUEST_DELAY = float(os.environ.get("REQUEST_DELAY", "1.5"))
GRID_RESOLUTION = int(os.environ.get("GRID_RESOLUTION", "600"))
OUTPUT_PATH = os.environ.get("OUTPUT_PATH", "ireland_ghi_map.png")
OUTPUT_DPI = int(os.environ.get("OUTPUT_DPI", "150"))
# Top of the colour scale. Fixed (not per-run) so maps stay comparable; 1.2 leaves
# headroom above 1.0 -- with a 0-1 scale, ~69% of the land area of a mostly-clear
# day rendered at one flat top colour and the remaining variation was hidden.
COLOUR_VMAX = float(os.environ.get("COLOUR_VMAX", "1.2"))

# --- Data quality thresholds ---
# Minimum solar elevation for a usable clear-sky index. Near the horizon the
# clear-sky denominator is tiny and very sensitive to atmospheric
# assumptions, so kt blows up (seen: measured GHI 2.19x clear-sky at ~9.8 deg).
# 10 deg is a compromise: 15 deg is too strict for Irish winter (at the
# winter solstice, no more than 3 of the 30 grid points ever reach 15 deg,
# whereas 20-30 reach 10 deg around midday).
MIN_SOLAR_ELEVATION = float(os.environ.get("MIN_SOLAR_ELEVATION", "10"))
# Real clear-sky indices rarely exceed ~1.2 (brief cloud-edge enhancement).
# Anything above this is treated as an unreliable ratio and dropped, not
# capped -- capping turned a bad ratio into fake "data" at the cap value.
MAX_PLAUSIBLE_KT = float(os.environ.get("MAX_PLAUSIBLE_KT", "1.3"))
# Don't build a national map from a handful of points; leave the previous
# map in place instead.
MIN_VALID_POINTS = int(os.environ.get("MIN_VALID_POINTS", "10"))
# Optional verification archive. If set (e.g. /app/archive/map_points), each run saves the raw
# gzipped API response for every grid point and a per-point summary CSV (kt, entry counts, and
# how many entries each filter discarded). Left unset, nothing extra is written. A failure here
# never stops the map from being produced.
MAP_ARCHIVE_DIR = os.environ.get("MAP_ARCHIVE_DIR", "").strip()

MASK_FILE = "mask_polygon.wkb"
COUNTIES_FILE = "counties_display.geojson"
HWM_FILE = "hwm_display.geojson"

LAT_MIN, LAT_MAX = 51.3, 55.5
LON_MIN, LON_MAX = -10.7, -5.5


def fetch_ghi_series(lat, lon, timeout=30, raw_path=None):
    """
    Fetch the WDB forecast for a point and return EVERY instantaneous record
    (from == to) in the response, as a list of (datetime, ghi) tuples.

    WDB has no time-range query -- a request for one point already returns
    its whole multi-day series regardless of what's used from it. Fetching
    the full series and using many entries from it (today's valid daylight
    hours, see sample_ireland_grid_daily_average) is therefore free compared
    to the old approach of fetching the same payload and keeping only the
    single nearest-in-time entry.
    """
    url = f"http://openaccess.pf.api.met.ie/metno-wdb2ts/locationforecast?lat={lat};long={lon}"
    response = requests.get(url, timeout=timeout)
    if response.status_code != 200:
        return []

    if raw_path is not None:
        try:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(raw_path, 'wb') as f:
                f.write(response.content)
        except Exception as e:
            print(f"  -> could not save raw response: {e}")

    root = ET.fromstring(response.text)
    entries = []
    for time_el in root.iter('time'):
        from_time = time_el.attrib.get('from')
        to_time = time_el.attrib.get('to')
        if from_time != to_time:
            continue
        loc = time_el.find('location')
        if loc is None:
            continue

        ghi_el = loc.find('globalRadiation')
        if ghi_el is None:
            continue
        ghi_value = ghi_el.attrib.get('value')
        if ghi_value is None:
            continue

        entries.append((pd.to_datetime(from_time), float(ghi_value)))

    return entries


def classify_clear_sky_index(lat, lon, dt, ghi, altitude=0):
    """
    kt = GHI / GHI_clearsky. Returns (kt, reason): kt is None, with a reason of
    'low_sun', 'low_clearsky' or 'over_cap', outside the safe window; otherwise
    (kt, 'ok').

    Near sunrise/sunset, GHI_clearsky is small and highly sensitive to
    minor atmospheric assumptions, so kt becomes numerically unstable --
    small real-world discrepancies produce huge, physically meaningless
    ratios (seen in practice: a measured GHI over 2x the clear-sky value
    at 17:00 UTC in late September, when the sun is already low). A
    solar-elevation cutoff (not just "is the clearsky value near zero")
    is standard practice for exactly this reason.
    """
    location = pvlib.location.Location(lat, lon, tz='UTC', altitude=altitude)
    times = pd.DatetimeIndex([dt])

    solar_position = location.get_solarposition(times)
    elevation = solar_position['apparent_elevation'].iloc[0]
    if elevation < MIN_SOLAR_ELEVATION:
        return None, 'low_sun'

    clearsky = location.get_clearsky(times, model='ineichen')
    ghi_clear = clearsky['ghi'].iloc[0]

    if ghi_clear <= 1:
        return None, 'low_clearsky'

    kt = ghi / ghi_clear
    if kt > MAX_PLAUSIBLE_KT:
        # Physically implausible ratio -- drop the point rather than
        # capping it and pretending it's a real measurement.
        return None, 'over_cap'
    return float(kt), 'ok'


def compute_clear_sky_index(lat, lon, dt, ghi, altitude=0):
    """Unchanged behaviour: kt, or None if the entry is discarded."""
    return classify_clear_sky_index(lat, lon, dt, ghi, altitude)[0]


def sample_ireland_grid(n_lat, n_lon, delay, target_date=None, raw_dir=None):
    """
    Sample a grid of points across Ireland. For each point, fetch its whole
    forecast series once, keep only today's entries, run each through the
    same per-instant elevation/plausibility filter as before
    (compute_clear_sky_index), and average whatever passes. One map per day,
    representing the day's expected conditions overall rather than a single
    moment -- intended to replace several same-day instantaneous snapshots,
    not to approximate the same thing with less data.
    """
    if target_date is None:
        target_date = datetime.now(timezone.utc).date()

    lats = np.linspace(LAT_MIN, LAT_MAX, n_lat)
    lons = np.linspace(LON_MIN, LON_MAX, n_lon)

    results = []
    point_log = []   # one row per grid point, including points that failed or were discarded
    total = n_lat * n_lon
    count = 0

    for lat in lats:
        for lon in lons:
            count += 1
            print(f"[{count}/{total}] Fetching {lat:.3f}, {lon:.3f}...")

            raw_path = (Path(raw_dir) / f"{lat:.3f}_{lon:.3f}.xml.gz") if raw_dir else None
            row = {'lat': lat, 'lon': lon, 'status': '', 'kt': np.nan, 'n_entries_today': 0,
                   'n_valid': 0, 'n_low_sun': 0, 'n_low_clearsky': 0, 'n_over_cap': 0}
            point_log.append(row)

            try:
                series = fetch_ghi_series(lat, lon, raw_path=raw_path)
            except Exception as e:
                print(f"  -> request failed: {e}, skipping")
                row['status'] = 'request_failed'
                continue

            todays_entries = [(dt, ghi) for dt, ghi in series if dt.date() == target_date]
            row['n_entries_today'] = len(todays_entries)
            if not todays_entries:
                print("  -> no entries for today in the response, skipping")
                row['status'] = 'no_entries_today'
                continue

            kts = []
            for dt, ghi in todays_entries:
                kt, reason = classify_clear_sky_index(lat, lon, dt, ghi)
                if kt is not None:
                    kts.append(kt)
                else:
                    row['n_' + reason] += 1

            row['n_valid'] = len(kts)
            if not kts:
                print(f"  -> all {len(todays_entries)} of today's entries outside usable range, skipping")
                row['status'] = 'no_usable_entries'
                continue

            row['status'] = 'ok'
            row['kt'] = float(np.mean(kts))

            results.append({
                'lat': lat, 'lon': lon,
                'kt': float(np.mean(kts)),
                'n_samples': len(kts),
                'datetime': pd.Timestamp(target_date, tz='UTC'),  # the day being represented
            })
            time.sleep(delay)

    return pd.DataFrame(results), pd.DataFrame(point_log)


def krige_and_mask(df):
    """Interpolate sample points to a continuous grid, masked to Ireland's land area."""
    from pykrige.ok import OrdinaryKriging
    from shapely import contains_xy

    with open(MASK_FILE, 'rb') as f:
        mask_polygon = wkb.loads(f.read())

    # Grid over the land mask's own extent (plus a small pad), NOT the
    # weather-sampling bounds. The coast extends slightly past the sampling
    # box (east to ~-5.43 deg vs the box edge at -5.5), and cells outside
    # the grid get no fill at all -- that left an unfilled sliver along the
    # outer east coast of the Ards Peninsula. Kriging extrapolates only a few
    # km beyond the outermost sample points here, which is harmless.
    minx, miny, maxx, maxy = mask_polygon.bounds
    pad = 0.02
    grid_lon = np.linspace(minx - pad, maxx + pad, GRID_RESOLUTION)
    grid_lat = np.linspace(miny - pad, maxy + pad, GRID_RESOLUTION)
    lon_mesh, lat_mesh = np.meshgrid(grid_lon, grid_lat)
    mask = contains_xy(mask_polygon, lon_mesh, lat_mesh)

    # Kriging needs real spatial variance to fit a variogram against. If
    # every sample point came back (near-)identical -- e.g. a genuinely
    # uniformly overcast/clear day nationwide -- the variogram model has
    # nothing to fit and pykrige raises rather than degrading gracefully.
    # Fall back to a flat map at that constant value instead of crashing
    # the whole scheduled job over a legitimate (if visually boring) case.
    if df['kt'].std() < 1e-6:
        print(f"Sample values have ~zero variance (all ~{df['kt'].mean():.3f}); "
              f"skipping kriging, using a flat map for this run.")
        z = np.full_like(lon_mesh, df['kt'].mean(), dtype=float)
    else:
        OK = OrdinaryKriging(
            df['lon'].values, df['lat'].values, df['kt'].values,
            variogram_model='linear', verbose=False, enable_plotting=False
        )
        z, _ = OK.execute('grid', grid_lon, grid_lat)

    z_masked = np.where(mask, z, np.nan)

    return lon_mesh, lat_mesh, z_masked


def render_map(lon_mesh, lat_mesh, z_masked, timestamp, output_path, dpi):
    counties = gpd.read_file(COUNTIES_FILE)
    hwm = gpd.read_file(HWM_FILE)

    with open(MASK_FILE, 'rb') as f:
        mask_polygon = wkb.loads(f.read())
    mask_gdf = gpd.GeoDataFrame(geometry=[mask_polygon], crs='EPSG:4326')

    # Frame the plot to the real coastline's own extent (plus padding),
    # not the weather-sampling grid's bounds -- the two aren't guaranteed
    # to match, and part of the NE coast previously fell outside the
    # sampling box's edge and was clipped by the frame.
    minx, miny, maxx, maxy = mask_polygon.bounds
    pad = 0.15
    display_lon_min, display_lon_max = minx - pad, maxx + pad
    display_lat_min, display_lat_max = miny - pad, maxy + pad

    fig, ax = plt.subplots(figsize=(7, 9))
    img = ax.pcolormesh(lon_mesh, lat_mesh, z_masked, cmap='YlOrRd', vmin=0, vmax=COLOUR_VMAX, shading='auto')

    # Admin (county) borders: light, subtle guideline.
    counties.boundary.plot(ax=ax, color='lightgray', linewidth=0.4, alpha=0.8)
    # Coastline: the closed, gap-free mask outline -- always continuous.
    mask_gdf.boundary.plot(ax=ax, color='black', linewidth=0.9)
    # Extra fine detail on top, same colour.
    hwm.plot(ax=ax, color='black', linewidth=0.5)

    ax.set_xlim(display_lon_min, display_lon_max)
    ax.set_ylim(display_lat_min, display_lat_max)
    plt.colorbar(img, ax=ax, label='Clear-sky index (kt)')
    ax.set_title(f"Ireland clear-sky index — {timestamp} (today's daylight average)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"Saved map to {output_path}")


def any_valid_daylight(target_date=None):
    """
    Quick pre-check, before making any network calls: will the sun clear the
    elevation threshold ANYWHERE in Ireland at ANY point during target_date
    (default: today)? This now runs once, early, for the whole day ahead --
    not repeatedly through the day -- so the check looks across the day
    rather than at a single current instant. Checked at the four corners of
    the bounding box, hourly from 06:00 to 18:00 UTC (comfortably spanning
    sunrise to sunset at any time of year in Ireland): sunrise/sunset isn't
    simultaneous across the country, so a single-point or single-time check
    risks wrongly skipping a real partial-daylight day. Pure astronomical
    calculation, no HTTP requests involved.
    """
    if target_date is None:
        target_date = datetime.now(timezone.utc).date()

    hours = pd.date_range(f"{target_date} 06:00", f"{target_date} 18:00", freq="1h", tz="UTC")
    corners = [
        (LAT_MIN, LON_MIN), (LAT_MIN, LON_MAX),
        (LAT_MAX, LON_MIN), (LAT_MAX, LON_MAX),
    ]
    for lat, lon in corners:
        location = pvlib.location.Location(lat, lon, tz='UTC')
        elevation = location.get_solarposition(hours)['apparent_elevation']
        if (elevation >= MIN_SOLAR_ELEVATION).any():
            return True
    return False


def run():
    """
    One run, early each morning (intended schedule: ~05:30 UTC), producing
    ONE map for the whole day: each grid point's forecast is averaged across
    today's valid daylight hours, rather than sampling a single instant
    several times through the day. Replaces the previous 3x/day schedule --
    this is the only run of the day, not an additional one.
    """
    target_date = datetime.now(timezone.utc).date()

    if not any_valid_daylight(target_date):
        print(f"Sun will not clear the elevation threshold anywhere in Ireland "
              f"today ({target_date}) -- skipping without making any API calls, "
              f"leaving the existing map in place.")
        return

    run_stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H%MZ')
    raw_dir = (Path(MAP_ARCHIVE_DIR) / 'raw' / run_stamp) if MAP_ARCHIVE_DIR else None

    print(f"Sampling {N_LAT}x{N_LON} grid ({N_LAT * N_LON} points) for {target_date}, "
          f"{REQUEST_DELAY}s delay between requests...")
    df, point_log = sample_ireland_grid(N_LAT, N_LON, REQUEST_DELAY, target_date, raw_dir)

    if MAP_ARCHIVE_DIR:
        try:
            out = Path(MAP_ARCHIVE_DIR) / 'summary'
            out.mkdir(parents=True, exist_ok=True)
            log_df = point_log.copy()
            log_df.insert(0, 'run_utc', run_stamp)
            log_df.insert(1, 'target_date', str(target_date))
            log_df.to_csv(out / f"{run_stamp}.csv", index=False)
            print(f"Saved per-point summary and raw responses under {MAP_ARCHIVE_DIR}")
        except Exception as e:
            print(f"Could not save the point summary: {e} (the map is unaffected)")

    if len(df) < MIN_VALID_POINTS:
        # Can still happen near midwinter, when only part of the country
        # clears the elevation threshold even at midday. A national map
        # built from a handful of points would be misleading, so skip and
        # leave the previous map in place.
        print(f"Only {len(df)} usable points (need at least {MIN_VALID_POINTS}) -- "
              f"skipping this run, leaving the existing map in place.")
        return

    print(f"Got {len(df)} valid points (avg {df['n_samples'].mean():.1f} daylight "
          f"samples each). kt range: {df['kt'].min():.2f} - {df['kt'].max():.2f}")

    print("Kriging and masking...")
    lon_mesh, lat_mesh, z_masked = krige_and_mask(df)

    print("Rendering...")
    render_map(lon_mesh, lat_mesh, z_masked, target_date, OUTPUT_PATH, OUTPUT_DPI)


if __name__ == "__main__":
    run()
