# app.py — PV Forecast Streamlit Frontend

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
try:
    import streamlit.components.v1 as components  # legacy embed API, fallback only
except Exception:  # pragma: no cover
    components = None
import requests
import pandas as pd
import matplotlib.pyplot as plt
import folium
from streamlit_folium import st_folium

from ireland_places import PLACES

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

IRELAND_BOUNDS = {"lat_min": 51.3, "lat_max": 55.5, "lon_min": -10.7, "lon_max": -5.5}

# National clear-sky-index map, written by the separate `raster` container into
# a shared volume (mounted read-only here).
MAP_PATH = Path(os.environ.get("MAP_PATH", "/app/output/ireland_ghi_map.png"))
# Staleness is now judged by calendar date (is the map from today?), not a
# rolling hour count -- see is_stale in render_national_map(), since the map
# is only generated once a day and a same-day map being many hours old is
# completely normal, not a sign anything's wrong.

# Met Éireann's official weather-warnings widget. The API licence requires that if
# forecast data from the API is shown on a public website, Met Éireann's warnings are
# shown too, kept up to date, and not materially altered -- embedding their own widget
# satisfies this and stays correct through changes to their warning feeds.
WARNINGS_WIDGET_URL = "https://www.met.ie/widgets/national"
WARNINGS_PAGE_URL = "https://www.met.ie/warnings"
LICENCE_URL = "https://www.met.ie/cms/assets/uploads/2018/05/Met-%C3%89ireann-Open-Data-Custom-Licence_Final.odt"

# County boundaries (Census 1911 County) and coastline (High Water Mark -
# National Water Marks) used to build the national map's mask and outline.
# Both are Tailte Éireann (incorporating the former Ordnance Survey Ireland)
# datasets on the GeoHive open data platform, CC BY 4.0.
COUNTY_SOURCE_URL = "https://www.geohive.ie/datasets/f2b6a4199bd742b2b84f44abe273812a_0/about"
COASTLINE_SOURCE_URL = "https://data-osi.opendata.arcgis.com/datasets/osi::high-water-mark-national-water-marks-1/about"

st.set_page_config(page_title="Irish PV Forecast", layout="wide")
st.title("☀️ Irish Solar PV Forecast")
st.markdown("Solar conditions across Ireland, and a solar power forecast for your own location.")


def render_forecast(data, capacity_kw, tilt, azimuth, performance_ratio):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Capacity", f"{capacity_kw} kWp")
    col2.metric("Tilt", f"{tilt}°")
    col3.metric("Azimuth", f"{azimuth}°")
    col4.metric("Performance ratio", f"{performance_ratio:.2f}")

    st.subheader("Daily Energy Forecast (estimated DC)")
    daily = pd.DataFrame(data['daily_summary'])
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    ax1.bar(daily['date'], daily['daily_kwh'], color='steelblue', alpha=0.8)
    ax1.set_ylabel("Estimated DC energy (kWh)")
    ax1.set_xlabel("Date")
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')
    st.pyplot(fig1)

    st.subheader("Hourly Power Output (estimated DC)")
    hourly = pd.DataFrame(data['hourly_forecast'])
    hourly['datetime'] = pd.to_datetime(hourly['datetime'])
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(hourly['datetime'], hourly['dc_power_w'], color='orange', linewidth=1.5)
    ax2.fill_between(hourly['datetime'], hourly['dc_power_w'], alpha=0.3, color='orange')
    ax2.set_ylabel("Estimated DC power (W)")
    ax2.set_xlabel("Date")
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)
    st.caption("Estimated DC output at the panels. Inverter losses are not included, "
               "so the AC energy shown by an inverter or meter will be a few percent lower.")

    with st.expander("View raw hourly data"):
        st.dataframe(hourly[['datetime', 'ghi', 'temperature_c', 'cloudiness_pct', 'dc_power_w']])


def fetch_and_render_by_coords(lat, lon, capacity_kw, tilt, azimuth, performance_ratio, label):
    with st.spinner(f"Fetching forecast for {label}..."):
        try:
            r = requests.get(
                f"{API_BASE}/forecast",
                params={
                    "lat": lat, "lon": lon, "capacity_kw": capacity_kw,
                    "tilt": tilt, "azimuth": azimuth, "performance_ratio": performance_ratio
                },
                timeout=30
            )
            if r.status_code != 200:
                st.error(f"Error: {r.json().get('detail', 'Unknown error')}")
            else:
                data = r.json()
                st.success(f"📍 {label}")
                render_forecast(data, capacity_kw, tilt, azimuth, performance_ratio)
        except requests.exceptions.Timeout:
            st.error("Request timed out — please try again")
        except Exception as e:
            st.error(f"Unexpected error: {str(e)}")


def format_age(delta):
    total_min = int(delta.total_seconds() // 60)
    if total_min < 60:
        return f"{max(total_min, 0)} min"
    hours, minutes = divmod(total_min, 60)
    if hours < 48:
        return f"{hours} h {minutes:02d} min"
    return f"{hours // 24} days"


def embed_url(url, width, height):
    """Embed an external page. st.iframe on current Streamlit; legacy call on older versions."""
    if hasattr(st, "iframe"):
        st.iframe(url, width=width, height=height)
    elif components is not None:
        components.iframe(url, width=width, height=height)
    else:
        st.markdown(f"[Open in a new tab]({url})")


def render_warnings_widget():
    """Met Éireann's official colour-coded weather-warnings widget (same URL and size as their embed code)."""
    st.markdown("**⚠️ Current weather warnings**")
    embed_url(WARNINGS_WIDGET_URL, width=300, height=425)
    # A plain link too, so the warnings remain reachable if the embed is blocked or fails to load.
    st.caption(f"Source: Met Éireann. Full warnings: [{WARNINGS_PAGE_URL.replace('https://', '')}]({WARNINGS_PAGE_URL})")


def render_national_map():
    """Latest national clear-sky-index map, if the raster job has produced one."""
    st.subheader("🌤️ National solar picture")
    # Narrower than [1, 1]: the map is portrait (tall), so at equal width it
    # dominates the row's height far more than the text needs -- that left
    # unrelated content (e.g. a map-staleness warning) sitting beside
    # whatever happened to be at that height in the other column. A
    # narrower map column also renders a shorter image, easing the mismatch.
    col_map, col_text = st.columns([4, 5])

    with col_text:
        st.markdown(
            "This map shows how much of the sunshine possible under a cloudless "
            "sky is forecast to reach the ground (the *clear-sky index*). Values "
            "near 1 mean close to cloudless conditions; lower values mean more "
            "cloud. Values slightly above 1 can occur."
        )
        st.markdown(
            "It is interpolated from Met Éireann forecasts at 90 sample points "
            "across the country, averaged across today's daylight hours, so it "
            "shows the broad pattern expected over the whole day rather than "
            "a single moment or local detail. For your own site, use the "
            "point forecast below."
        )
        st.caption(
            "Generated once, early each morning, from that day's forecast — "
            "it doesn't change again until the next morning's update."
        )

    with col_map:
        if not MAP_PATH.exists():
            st.info(
                "The national map isn't available yet. It is generated once "
                "each morning from that day's forecast."
            )
            return

        st.image(MAP_PATH.read_bytes())

        modified = datetime.fromtimestamp(MAP_PATH.stat().st_mtime, tz=timezone.utc)
        age = datetime.now(timezone.utc) - modified
        now_utc = datetime.now(timezone.utc)
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo("Europe/Dublin")
            local = modified.astimezone(tz)
            now_local = now_utc.astimezone(tz)
            stamp = f"{local:%d %b %H:%M} Irish time"
            is_stale = local.date() < now_local.date()  # not from today
        except Exception:
            stamp = f"{modified:%d %b %H:%M} UTC"
            is_stale = modified.date() < now_utc.date()

        st.caption(f"Map generated {stamp} ({format_age(age)} ago), covering the "
                   f"whole of that day.")

        if is_stale:
            st.warning(
                "This map is from an earlier day, so it doesn't reflect today's "
                "forecast -- today's update may not have run yet, or may have failed."
            )


render_national_map()
st.divider()
st.subheader("📍 Solar forecast for a specific location")

# Module power density by panel grade, in kWp per m2 of actual panel area
# (i.e. module efficiency expressed as capacity per area). Typical current
# monocrystalline panels run roughly 18-22% efficient; older or budget
# panels are lower. These are rough categories, not a precise lookup.
PANEL_DENSITY_KWP_PER_M2 = {
    "Standard (~15-17% efficient)": 0.16,
    "Modern (~18-20% efficient)": 0.19,
    "High-efficiency (~21-23% efficient)": 0.22,
}

COMPASS_DIRECTIONS = ["North", "North-East", "East", "South-East",
                      "South", "South-West", "West", "North-West"]


def compass_label(azimuth_deg):
    idx = int((azimuth_deg % 360 + 22.5) // 45) % 8
    return COMPASS_DIRECTIONS[idx]


if "capacity_kw" not in st.session_state:
    st.session_state.capacity_kw = 4.0

with st.sidebar:
    st.header("System Parameters")
    capacity_kw = st.slider(
        "System Capacity (kWp)", 1.0, 20.0, step=0.5, key="capacity_kw",
        help="Rated DC capacity of the array (kWp), as quoted by an installer.",
    )

    def _apply_area_estimate():
        # Runs as an on_click callback, i.e. BEFORE the script reruns and the
        # capacity slider widget is redrawn -- setting session_state directly
        # inside a normal `if st.button(...):` block happens AFTER that
        # widget is already instantiated this run, which Streamlit rejects.
        area = st.session_state["_area_m2"]
        density = PANEL_DENSITY_KWP_PER_M2[st.session_state["_panel_grade"]]
        snapped = round(area * density * 2) / 2  # match the slider's 0.5 step
        st.session_state.capacity_kw = min(max(snapped, 1.0), 20.0)

    with st.expander("📐 Don't know your capacity? Estimate from panel area"):
        area_m2 = st.number_input(
            "Total panel area (m²)", min_value=1.0, max_value=150.0, value=20.0, step=1.0,
            key="_area_m2",
            help="The actual area of the panels themselves, not the roof space around them.",
        )
        panel_grade = st.select_slider(
            "Panel grade", options=list(PANEL_DENSITY_KWP_PER_M2.keys()),
            value="Modern (~18-20% efficient)", key="_panel_grade",
        )
        estimated_kwp = area_m2 * PANEL_DENSITY_KWP_PER_M2[panel_grade]
        st.caption(f"Estimated capacity: **{estimated_kwp:.1f} kWp**")
        if not (1.0 <= estimated_kwp <= 20.0):
            st.caption(
                f"(Outside the slider's 1-20 kWp range; the estimate will be "
                "clamped to fit if you use it.)"
            )
        st.button("Use this estimate", on_click=_apply_area_estimate)

    tilt = st.slider("Panel Tilt (degrees)", 0, 90, 35)

    azimuth = st.slider("Panel Azimuth (degrees)", 0, 360, 180)
    st.caption(f"≈ facing **{compass_label(azimuth)}**")

    performance_ratio = st.slider(
        "System Performance Ratio", 0.60, 0.90, 0.86, 0.01,
        help=("Non-thermal DC losses: soiling, shading, module mismatch, wiring, "
              "connectors, degradation and downtime. Cell temperature is modelled "
              "separately and inverter losses are not included. 0.86 is the default; "
              "use a lower value for a shaded or older system."),
    )

# A full Eircode = routing key (3 chars, or D6W) + 4-character unique identifier. The free
# geocoder (Nominatim/OpenStreetMap) cannot resolve these -- the data is proprietary -- so
# they are caught here instead of being sent to a third party only to fail with a 404.
EIRCODE_PATTERN = re.compile(r"^(D6W|[ACDEFHKNPRTVWXY]\d{2})\s?[0-9ACDEFHKNPRTVWXY]{4}$", re.IGNORECASE)

tab_address, tab_places, tab_map = st.tabs([
    "📍 Enter an address", "📮 Choose a town / Eircode area", "🗺️ Click a location on the map"
])

with tab_address:
    address = st.text_input(
        "Location (address or town)",
        value="",
        placeholder="e.g. Cork City, Sandyford, or Main Street, Galway",
    )
    st.caption(
        "Addresses you type are sent to OpenStreetMap's Nominatim geocoder (run by the "
        "OpenStreetMap Foundation, UK) to find coordinates, and the coordinates are then sent to "
        "Met Éireann for the forecast. This site does not store or log what you type. If you'd "
        "rather not share an address, use the town list or the map instead."
    )
    if st.button("Get Forecast", key="address_button"):
        if not address.strip():
            st.warning("Enter a location first.")
        elif EIRCODE_PATTERN.match(address.strip()):
            routing_key = address.strip().upper().replace(" ", "")[:3]
            st.info(
                f"That looks like a full Eircode. Full Eircode lookup isn't available, because "
                f"the data isn't openly published. Nothing has been sent anywhere. Choose the "
                f"routing area ({routing_key}) in the \"Choose a town / Eircode area\" tab instead."
            )
        else:
            with st.spinner("Fetching forecast..."):
                try:
                    r = requests.get(
                        f"{API_BASE}/forecast/address",
                        params={
                            "address": address, "capacity_kw": capacity_kw,
                            "tilt": tilt, "azimuth": azimuth, "performance_ratio": performance_ratio
                        },
                        timeout=30
                    )
                    if r.status_code != 200:
                        st.error(f"Error: {r.json().get('detail', 'Unknown error')}")
                    else:
                        data = r.json()
                        st.success(f"📍 {data['location']['resolved']}")
                        render_forecast(data, capacity_kw, tilt, azimuth, performance_ratio)
                except requests.exceptions.Timeout:
                    st.error("Request timed out — please try again")
                except Exception as e:
                    st.error(f"Unexpected error: {str(e)}")

with tab_places:
    st.markdown(
        "Don't know the exact address? Pick a post town or Eircode routing "
        "area below — start typing to filter the list."
    )
    options = [f"{name} ({routing_key}), {county}" for name, routing_key, county, _, _ in PLACES]
    selected = st.selectbox(
        "Town / Eircode area",
        options=options,
        index=None,
        placeholder="Start typing a town name or Eircode (e.g. 'Galway' or 'H91')...",
    )
    if st.button("Get Forecast", key="places_button"):
        if selected is None:
            st.warning("Choose a town or area first.")
        else:
            idx = options.index(selected)
            name, routing_key, county, lat, lon = PLACES[idx]
            fetch_and_render_by_coords(lat, lon, capacity_kw, tilt, azimuth, performance_ratio, selected)

with tab_map:
    st.markdown("Click anywhere within Ireland to get a forecast for that point.")

    m = folium.Map(location=[53.4, -8.0], zoom_start=7, tiles="OpenStreetMap")
    map_state = st_folium(m, height=450, width=None, key="location_picker")

    clicked = map_state.get("last_clicked") if map_state else None

    if clicked:
        lat, lon = clicked["lat"], clicked["lng"]
        if not (IRELAND_BOUNDS["lat_min"] <= lat <= IRELAND_BOUNDS["lat_max"]
                and IRELAND_BOUNDS["lon_min"] <= lon <= IRELAND_BOUNDS["lon_max"]):
            st.warning(f"({lat:.3f}, {lon:.3f}) is outside Ireland's bounds — click a point on land.")
        else:
            fetch_and_render_by_coords(
                lat, lon, capacity_kw, tilt, azimuth, performance_ratio, f"({lat:.3f}, {lon:.3f})"
            )


st.divider()
render_warnings_widget()

st.divider()
st.caption(
    "Forecast data and weather warnings: [Met Éireann](https://www.met.ie), used under the "
    f"[Met Éireann Open Data licence]({LICENCE_URL}) (CC BY 4.0 with additional conditions). "
    "Met Éireann has not endorsed this service and accepts no liability for errors or omissions "
    "in its data. The forecast data has been modified here: interpolated, converted to "
    "plane-of-array irradiance, and turned into estimated PV output."
)
st.caption(
    f"County boundaries ([Census 1911 County]({COUNTY_SOURCE_URL})) and coastline "
    f"([High Water Mark - National Water Marks]({COASTLINE_SOURCE_URL})): "
    "Ordnance Survey Ireland / Tailte Éireann, via GeoHive, licensed under CC BY 4.0."
)
st.caption(
    "Location search: OpenStreetMap Nominatim; © OpenStreetMap contributors. "
    "Solar output figures are indicative estimates, not guarantees of what a system will produce."
)
st.caption(
    "Privacy: the interactive map's tiles (OpenStreetMap) and the weather-warnings widget "
    "(Met Éireann) are loaded directly by your browser from those services, so they can see "
    "your IP address."
)
