# Irish PV forecast (pvforecasting.ie)

Source code of the web application described in the MSc dissertation *Near-term Solar PV Production Forecasting for Irish Households: An Open-Data, Physics-Based Web GIS Application* (TU Dublin, 2026). Given a location in Ireland, system size, tilt and azimuth, it takes Met Éireann's open point forecast (up to 10 days ahead), runs it through a pvlib model chain (10-minute sub-steps, Ineichen–Perez clear sky, Erbs, isotropic transposition, cell-temperature model) and shows the expected DC energy. A daily national map of the clear-sky index is interpolated by ordinary kriging from 90 sampling points.

**Releases.** `v1.0-submission` contains only the six Python files printed in Appendix C of the dissertation, byte for byte as deployed. `v1.1-examination` (this version) adds the container files, evaluation scripts, the analyses run for the examiners and the tests. Its six application files are those of v1.0 except for one comment in `frontend/ireland_places.py` (the executable code is identical); `CHECKSUMS.txt` lists their SHA-256 values.

## Run locally
Needs Docker. From this folder: `docker compose up --build backend frontend`. The app is at http://127.0.0.1:8501 and the API documentation at http://127.0.0.1:8000/docs. The national map is made by `docker compose run --rm raster`; before building that image place the two Tailte Éireann boundary files `counties.geojson` and `hwm.geojson` in `raster/` (not included, see below). Without them the app runs and reports that the map is not available.

## Tests
`pip install -r requirements-tests.txt` (Python 3.11) then `python3 -m pytest -q tests`. The 37 tests use synthetic inputs and need no network or data.

## Verification
`archive_forecasts.py` (run daily, see `deploy/crontab.example`) stores the raw Met Éireann forecasts and downloads the observation files; the archive is **not** included. `evaluation/` and `examiner_analyses/` read that archive and reproduce the dissertation's tables; each script's header states its arguments.

## Data sources and licences
- Met Éireann open data: forecast API (CC BY 4.0 with an additional requirement to display Met Éireann's weather warnings alongside the forecast) and one-minute solar radiation observations (CC BY 4.0). Met Éireann has not endorsed this service.
- OpenStreetMap: map tiles and Nominatim geocoding, © OpenStreetMap contributors, ODbL.
- Tailte Éireann (via GeoHive): Census 1911 County and National Water Marks datasets, CC BY 4.0, used for the land mask and outlines.
- GeoNames (CC BY 4.0) and Wikipedia: reference points used to check the town coordinates in `frontend/ireland_places.py`; Eircode routing keys from the Eircode list.

## Limitations
Forecasts were verified against irradiance measurements at four stations; household power was never compared with measured output. Daily-energy figures are model estimates. The dissertation gives the verification results and their limits.

## Licence
MIT, see `LICENSE`. To cite, see `CITATION.cff`.
