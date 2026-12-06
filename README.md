# Irish PV forecast (pvforecasting.ie): release v1.0-submission

Source code of the web application described in the MSc dissertation *Near-term Solar PV Production Forecasting for Irish Households: An Open-Data, Physics-Based Web GIS Application* (TU Dublin, 2026). Given a location in Ireland, system size, tilt and azimuth, it takes Met Éireann's open point forecast (up to 10 days ahead), runs it through a pvlib model chain and shows the expected DC energy. A daily national map of the clear-sky index is interpolated by ordinary kriging from 90 sampling points.

**This release** contains only the six Python files printed in Appendix C of the dissertation, byte for byte as deployed on 22 October 2026 (SHA-256 list in `CHECKSUMS.txt`; verify with `sha256sum -c CHECKSUMS.txt`). The listing in Appendix C has shortened comments; the executable code is identical. The container files, tests (`pytest`), evaluation scripts and examiner analyses are in release `v1.1-examination`, which also has the instructions for running the application with Docker.

| File | Role |
|---|---|
| `backend/main.py` | FastAPI service: Met Éireann forecast, model chain, geocoding |
| `frontend/app.py`, `frontend/ireland_places.py` | Streamlit user interface and list of towns |
| `raster/raster.py`, `raster/prepare_boundaries.py` | daily national clear-sky-index map; boundary preparation |
| `archive_forecasts.py` | daily archive of raw forecasts and observation files (data not included) |

## Data sources and licences
- Met Éireann open data: forecast API (CC BY 4.0 with an additional requirement to display Met Éireann's weather warnings alongside the forecast) and one-minute solar radiation observations (CC BY 4.0). Met Éireann has not endorsed this service.
- OpenStreetMap: map tiles and Nominatim geocoding, © OpenStreetMap contributors, ODbL.
- Tailte Éireann (via GeoHive): Census 1911 County and National Water Marks datasets, CC BY 4.0 (not included).
- GeoNames (CC BY 4.0) and Wikipedia: reference points used to check the town coordinates in `frontend/ireland_places.py`; Eircode routing keys from the Eircode list.

## Limitations
Forecasts were verified against irradiance measurements at four stations; household power was never compared with measured output. The dissertation gives the verification results and their limits.

## Licence
MIT, see `LICENSE`. To cite, see `CITATION.cff`.
