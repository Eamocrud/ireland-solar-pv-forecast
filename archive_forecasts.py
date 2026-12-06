# archive_forecasts.py — Daily archive to support forecast verification.
#
# WHY THIS EXISTS
# The WDB API only serves the CURRENT forecast; a forecast issued today can't be
# retrieved next week. To compare forecasts with what actually happened, every
# issued forecast has to be saved at the time. Observations are a different story:
# CAMS satellite irradiance can be retrieved after the fact, but Met Éireann's open
# pyranometer files (autosolHH.zip, one per hour of day) look like a rolling set that
# is overwritten, so those are archived here too.
#
# WHAT IT SAVES (raw bytes only -- no processing, so analysis choices stay open)
#   forecasts/YYYY-MM-DD/HHMMZ_<site>.xml.gz   full raw WDB response per site
#   observations/<stamp>_autosolHH.zip         raw pyranometer zip, only if changed
#   manifest.csv                               one row per attempt (status, size, notes)
#   state.json                                 content hashes, for de-duplication
#
# Intended to run once a day (see the cron line in the deployment notes), inside the
# existing raster image, with ARCHIVE_DIR bind-mounted to a folder on the host.

import csv
import gzip
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

ARCHIVE_DIR = Path(os.environ.get("ARCHIVE_DIR", "/app/archive"))
REQUEST_DELAY = float(os.environ.get("REQUEST_DELAY", "1.5"))     # between forecast requests
MAX_OBS_FILE_MB = float(os.environ.get("MAX_OBS_FILE_MB", "10"))   # guard: skip implausibly large files
TIMEOUT = 30

WDB_URL = "http://openaccess.pf.api.met.ie/metno-wdb2ts/locationforecast?lat={lat};long={lon}"
OBS_URL = "https://opendata2.met.ie/opendata2/awos/autosol{hh:02d}.zip"

# The first four are Met Éireann's open-data pyranometer stations (coordinates from
# Met Éireann's weather-observing-stations page), so forecasts there can be checked
# against real ground measurements. The last three add the main population centres,
# which can only be checked against satellite-derived irradiance (CAMS).
LOCATIONS = {
    "ballyhaise":       (54.0514, -7.3097),
    "johnstown_castle": (52.2978, -6.4967),
    "malin_head":       (55.3722, -7.3389),
    "gurteen":          (53.0531, -8.0086),
    "dublin":           (53.3500, -6.2600),
    "cork":             (51.8985, -8.4756),
    "galway":           (53.2707, -9.0568),
}

MANIFEST_FIELDS = ["fetched_utc", "kind", "name", "status", "bytes", "saved_path", "note"]


def log_manifest(row):
    path = ARCHIVE_DIR / "manifest.csv"
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def summarise_forecast(xml_bytes):
    """(number of instantaneous entries carrying globalRadiation, list of <model> attribute dicts)."""
    root = ET.fromstring(xml_bytes)
    models = [dict(m.attrib) for m in root.iter("model")]
    n = 0
    for t in root.iter("time"):
        if t.attrib.get("from") == t.attrib.get("to"):
            loc = t.find("location")
            if loc is not None and loc.find("globalRadiation") is not None:
                n += 1
    return n, models


def archive_forecast(name, lat, lon, now):
    """Fetch and save one site's raw forecast. Returns True on success."""
    url = WDB_URL.format(lat=lat, lon=lon)
    stamp = now.strftime("%Y-%m-%dT%H%M%SZ")
    note = ""
    content = None
    for attempt in (1, 2):
        try:
            r = requests.get(url, timeout=TIMEOUT)
            if r.status_code == 200 and r.content:
                content = r.content
                break
            note = f"HTTP {r.status_code}"
        except Exception as e:  # network error, timeout, ...
            note = f"error: {e}"
        if attempt == 1:
            time.sleep(5)  # one polite retry

    if content is None:
        log_manifest({"fetched_utc": stamp, "kind": "forecast", "name": name,
                      "status": "FAILED", "bytes": 0, "saved_path": "", "note": note})
        print(f"  {name}: FAILED ({note})")
        return False

    parsed_ok = True
    try:
        n, models = summarise_forecast(content)
        note = f"entries={n}; models={json.dumps(models, separators=(',', ':'))}"
    except Exception as e:
        parsed_ok = False
        note = f"could not be parsed: {e}"  # keep the bytes regardless, but don't call it OK

    out_dir = ARCHIVE_DIR / "forecasts" / now.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now.strftime('%H%MZ')}_{name}.xml.gz"
    with gzip.open(out_path, "wb") as f:
        f.write(content)

    status = "OK" if parsed_ok else "SAVED_UNPARSED"
    log_manifest({"fetched_utc": stamp, "kind": "forecast", "name": name, "status": status,
                  "bytes": len(content), "saved_path": str(out_path.relative_to(ARCHIVE_DIR)),
                  "note": note})
    print(f"  {name}: {status.lower()} ({len(content)} bytes; {note[:60]}...)")
    return parsed_ok


def load_state():
    p = ARCHIVE_DIR / "state.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    return {}


def archive_observation_file(hh, now, state):
    """Fetch autosolHH.zip; save raw bytes only if content differs from the last saved copy."""
    key = f"autosol{hh:02d}"
    url = OBS_URL.format(hh=hh)
    stamp = now.strftime("%Y-%m-%dT%H%M%SZ")
    limit = int(MAX_OBS_FILE_MB * 1e6)
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT) as r:
            if r.status_code != 200:
                log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key,
                              "status": f"HTTP {r.status_code}", "bytes": 0, "saved_path": "", "note": ""})
                return "missing"
            declared = int(r.headers.get("Content-Length") or 0)
            last_mod = r.headers.get("Last-Modified", "")
            if declared > limit:
                log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key,
                              "status": "SKIPPED_TOO_LARGE", "bytes": declared, "saved_path": "",
                              "note": f"declared {declared} bytes > limit {limit}; Last-Modified={last_mod}"})
                return "too_large"
            chunks, total = [], 0
            for chunk in r.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > limit:
                    log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key,
                                  "status": "SKIPPED_TOO_LARGE", "bytes": total, "saved_path": "",
                                  "note": "exceeded limit while streaming"})
                    return "too_large"
                chunks.append(chunk)
            content = b"".join(chunks)
    except Exception as e:
        log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key,
                      "status": "FAILED", "bytes": 0, "saved_path": "", "note": f"error: {e}"})
        return "failed"

    digest = hashlib.sha256(content).hexdigest()
    if state.get(key) == digest:
        log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key, "status": "UNCHANGED",
                      "bytes": len(content), "saved_path": "", "note": f"Last-Modified={last_mod}"})
        return "unchanged"

    out_dir = ARCHIVE_DIR / "observations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now.strftime('%Y-%m-%dT%H%MZ')}_{key}.zip"
    out_path.write_bytes(content)
    state[key] = digest
    log_manifest({"fetched_utc": stamp, "kind": "observation", "name": key, "status": "OK",
                  "bytes": len(content), "saved_path": str(out_path.relative_to(ARCHIVE_DIR)),
                  "note": f"Last-Modified={last_mod}"})
    return "saved"


def run():
    now = datetime.now(timezone.utc)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Archive run at {now:%Y-%m-%d %H:%M:%S} UTC -> {ARCHIVE_DIR}")

    print(f"Forecasts ({len(LOCATIONS)} sites):")
    ok = 0
    for i, (name, (lat, lon)) in enumerate(LOCATIONS.items()):
        if archive_forecast(name, lat, lon, now):
            ok += 1
        if i < len(LOCATIONS) - 1:
            time.sleep(REQUEST_DELAY)

    print("Pyranometer files (24 hourly files):")
    state = load_state()
    counts = {}
    for hh in range(24):
        result = archive_observation_file(hh, now, state)
        counts[result] = counts.get(result, 0) + 1
        time.sleep(0.5)
    (ARCHIVE_DIR / "state.json").write_text(json.dumps(state, indent=1))

    print(f"Forecasts saved: {ok}/{len(LOCATIONS)}. Observation files: {counts}")


if __name__ == "__main__":
    run()
    sys.exit(0)
