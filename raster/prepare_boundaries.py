# prepare_boundaries.py — Run ONCE (at Docker build time), not on the schedule.
#
# Takes the raw source files (counties.geojson, hwm.geojson) and produces
# lightweight, pre-processed artifacts that raster.py loads quickly on
# every scheduled run:
#
#   mask_polygon.wkb       -- single dissolved 32-county polygon (for masking)
#   counties_display.geojson -- 32 clean county polygons (for border overlay)
#   hwm_display.geojson    -- simplified detailed coastline (for outline overlay)
#
# The expensive dissolve (~30s) and the coastline simplification happen
# here, once, so the scheduled job never repeats that work.

import geopandas as gpd
from shapely.ops import unary_union
from shapely.geometry import Point, box

RAW_COUNTIES = "counties.geojson"
RAW_HWM = "hwm.geojson"

MASK_OUT = "mask_polygon.wkb"
COUNTIES_OUT = "counties_display.geojson"
HWM_OUT = "hwm_display.geojson"

# Known inland points, well away from the coast, used to identify which
# fragment of a split county polygon is the true landmass (see
# correct_county_coast_against_hwm() below). One per county needing correction.
LIMERICK_INLAND_POINT = Point(-8.63, 52.66)       # Limerick city
KERRY_INLAND_POINT = Point(-9.4833, 52.4500)      # Listowel

# Kerry's full county polygon spans a huge, highly complex Atlantic coastline
# (Dingle and Iveragh peninsulas) -- buffering the WHOLE county, as done for
# Limerick, pulls in 16,000+ HWM segments and the line union becomes
# intractable. Restricting to just the estuary-adjacent area (where the
# straight-cut problem actually is) keeps this fast and leaves the rest of
# Kerry's coastline untouched.
KERRY_ESTUARY_BOX = box(-9.80, 52.40, -9.25, 52.65)


def correct_county_coast_against_hwm(gdf, hwm_raw, county_label, inland_point, clip_box=None, buffer_deg=0.02):
    """
    Several source county polygons include a strip of Shannon Estuary tidal
    water as land (likely reflecting historical county jurisdiction extending
    into the water -- checked five other Irish estuaries/harbours and all
    were correctly excluded, so this appears specific to the Shannon).
    Unlike a hand-drawn approximation, this uses the real HWM survey
    coastline to split the county's polygon and keep only the fragment
    connected to known inland territory, so the corrected edge exactly
    follows the true coastline rather than approximating it.

    If clip_box is given, only the portion of the county within it is
    touched (and only HWM lines near that box are used) -- for a county
    whose own full extent is too large/complex to buffer in full. Otherwise
    the whole county polygon is used, as for Limerick.
    """
    idx = gdf[gdf["geolabel"].str.contains(county_label, na=False)].index[0]
    county = gdf.loc[idx, "geometry"]

    if clip_box is not None:
        region = clip_box.buffer(buffer_deg)
        county_region = county.intersection(region)
        county_outside = county.difference(region)
    else:
        region = county.buffer(buffer_deg)
        county_region = county
        county_outside = None

    hwm_clip = hwm_raw[hwm_raw.intersects(region)]
    hwm_lines_union = unary_union(hwm_clip.geometry.values)
    hwm_buffered = hwm_lines_union.buffer(0.0003)

    fragments = county_region.difference(hwm_buffered)
    if fragments.geom_type == "Polygon":
        corrected_region = fragments if fragments.contains(inland_point) else county_region
    else:
        matching = [f for f in fragments.geoms if f.contains(inland_point)]
        corrected_region = matching[0] if matching else county_region  # fall back if something's off

    corrected = unary_union([corrected_region, county_outside]) if county_outside is not None else corrected_region

    gdf.loc[idx, "geometry"] = corrected
    return gdf


def prepare_counties():
    print("Loading raw county boundaries...")
    gdf = gpd.read_file(RAW_COUNTIES)
    gdf["geometry"] = gdf.geometry.buffer(0)  # fix any invalid geometries

    # Merge Belfast City into Antrim (larger shared border of the two)
    belfast_geom = gdf.loc[
        gdf["geolabel"].str.contains("Belfast City", na=False), "geometry"
    ].iloc[0]
    antrim_idx = gdf[gdf["geolabel"].str.contains("Antrim", na=False)].index[0]
    gdf.loc[antrim_idx, "geometry"] = unary_union(
        [gdf.loc[antrim_idx, "geometry"], belfast_geom]
    )
    gdf.loc[antrim_idx, "geolabel"] = "Antrim"

    # Merge Dublin City into Dublin County
    dublin_city_geom = gdf.loc[
        gdf["geolabel"].str.contains("Dublin City", na=False), "geometry"
    ].iloc[0]
    dublin_county_idx = gdf[gdf["geolabel"].str.contains("Dublin County", na=False)].index[0]
    gdf.loc[dublin_county_idx, "geometry"] = unary_union(
        [gdf.loc[dublin_county_idx, "geometry"], dublin_city_geom]
    )
    gdf.loc[dublin_county_idx, "geolabel"] = "Dublin"

    gdf_clean = gdf[
        ~gdf["geolabel"].isin(
            ["Belfast City (or County Borough), Belfast", "Dublin City, Dublin"]
        )
    ].reset_index(drop=True)

    print("Correcting Limerick's and Kerry's Shannon Estuary coastline against real HWM data...")
    hwm_raw = gpd.read_file(RAW_HWM)
    gdf_clean = correct_county_coast_against_hwm(gdf_clean, hwm_raw, "Limerick", LIMERICK_INLAND_POINT)
    gdf_clean = correct_county_coast_against_hwm(
        gdf_clean, hwm_raw, "Kerry", KERRY_INLAND_POINT, clip_box=KERRY_ESTUARY_BOX
    )

    print(f"Cleaned to {len(gdf_clean)} counties (from {len(gdf)})")
    gdf_clean.to_file(COUNTIES_OUT, driver="GeoJSON")
    print(f"Saved {COUNTIES_OUT}")

    print("Dissolving into single mask polygon (this is the slow step, ~30s)...")
    mask_polygon = unary_union(gdf_clean.geometry.values)

    # Adjacent census county polygons don't share exact topology (tiny
    # gaps/mismatches from the original digitization), so the dissolve
    # leaves faint internal seams even though the shapes are individually
    # valid. A small morphological closing (simplify + buffer out/in by a
    # few tens of metres) snaps these shut without visibly affecting the
    # real coastline, which operates at a much coarser scale than these gaps.
    print("Closing internal seams between adjacent county polygons...")
    gdf_itm = gpd.GeoDataFrame(geometry=[mask_polygon], crs="EPSG:4326").to_crs("EPSG:2157")
    simplified = gdf_itm.geometry.iloc[0].simplify(tolerance=20)
    closed = simplified.buffer(30, resolution=2).buffer(-30, resolution=2)
    mask_polygon = gpd.GeoDataFrame(geometry=[closed], crs="EPSG:2157").to_crs("EPSG:4326").geometry.iloc[0]

    with open(MASK_OUT, "wb") as f:
        f.write(mask_polygon.wkb)
    print(f"Saved {MASK_OUT}")


def prepare_hwm():
    print("Loading raw HWM coastline...")
    hwm = gpd.read_file(RAW_HWM)
    hwm_itm = hwm.to_crs("EPSG:2157")
    hwm_itm["geometry"] = hwm_itm.geometry.simplify(tolerance=100)
    hwm_display = hwm_itm.to_crs("EPSG:4326")
    hwm_display.to_file(HWM_OUT, driver="GeoJSON")
    print(f"Saved {HWM_OUT}")


if __name__ == "__main__":
    prepare_counties()
    prepare_hwm()
    print("Done. Bake mask_polygon.wkb, counties_display.geojson, and "
          "hwm_display.geojson into the image; the raw source files are "
          "no longer needed at runtime.")
