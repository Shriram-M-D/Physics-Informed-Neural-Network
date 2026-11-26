# Data Sources: all free, all real observations or reanalysis

| # | Dataset | Provider | Used for | Access | Account? | Script |
|---|---|---|---|---|---|---|
| 1 | GRACE/GRACE-FO JPL Mascon RL06.3 **CRI** v04 (`TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4`) | NASA JPL / PO.DAAC | Terrestrial water storage anomaly + 1-σ | `earthaccess` | **NASA Earthdata (free)** | `scripts/download_grace.py` |
| 2 | ERA5-Land monthly means (`reanalysis-era5-land-monthly-means`) | ECMWF / Copernicus CDS | Precipitation, evaporation, runoff, 4-layer soil water, 2 m temperature | `cdsapi` | **Copernicus CDS (free)** + accept the licence | `scripts/download_era5.py` |
| 3 | **"CGWB – Changes in Depth to Water Level"** (`cgwb-changes-in-depth-to-water-level.csv`, all-India, 2013-01 → 2023-03; extracted from India-WRIS) | CGWB, via India Data Portal | Point depth-to-water observations, 4 rounds a year | **Manual download** (done; file in `data/raw/wells/`) | No | `scripts/process_wells.py` |
| 4 | India ADM1 boundaries (geoBoundaries gbOpen, CC BY 4.0) | geoBoundaries | Karnataka polygon / mask | Direct download | No | `scripts/download_boundaries.py` |
| 4b | Copernicus DEM GLO-90 (3″ ≈ 90 m, EGM2008 heights) | ESA / Copernicus via AWS Open Data | Ground elevation: 0.05° grid + per-well elevation → head = z − depth-to-water | Direct download (52 land tiles; 4 ocean tiles don't exist) | No | `scripts/download_dem.py` |
| 5 | Burgers reference solution `burgers_shock.mat` | Raissi et al. (2019) public repo | R0 verification only, never used as hydrological data | Direct download | No | `scripts/run_r0_burgers.py` |

**Rules:** no gap filling or synthetic values are introduced into observational data. Missing months stay missing. Verification benchmarks (R0–R4) and the FloPy twin are labelled as verification and are never reported as observations.

---

## 1. NASA Earthdata account (GRACE)

1. Register at https://urs.earthdata.nasa.gov/users/new (free).
2. Log in. Under **Applications → Authorized Apps**, approve **"PO.DAAC"** if asked. It is usually approved automatically on first download.
3. In `backend/.env`, set:
   ```
   EARTHDATA_USERNAME=your_username
   EARTHDATA_PASSWORD=your_password
   ```
4. Run `python scripts/download_grace.py` (one global file, ~300–500 MB).

## 2. Copernicus CDS account (ERA5-Land)

1. Register at https://cds.climate.copernicus.eu (free; an ECMWF account).
2. Open the dataset page **"ERA5-Land monthly averaged data from 1950 to present"** → **Download** tab. Scroll to **Terms of use** and click **Accept**. Requests fail until you do this.
3. Copy your **Personal Access Token** from your profile page (https://cds.climate.copernicus.eu/profile).
4. In `backend/.env`, set:
   ```
   CDSAPI_URL=https://cds.climate.copernicus.eu/api
   CDSAPI_KEY=your-personal-access-token
   ```
5. Run `python scripts/download_era5.py`. It sends one request per year (2002–2025). CDS queues requests, so expect roughly 1–3 minutes per year.

## 3. Groundwater levels

### 3a. What we use: India Data Portal CGWB export (done, 26 Nov 2026)

`data/raw/wells/cgwb-changes-in-depth-to-water-level.csv` (68.6 MB, all-India). Profile of the Karnataka subset:

| Item | Value |
|---|---|
| Karnataka rows / stations | 44,534 rows · 2,069 stations (no station code, so station = name + coordinates) · all 30 districts |
| Period | 2013-01 → 2022-04. 2013–2019 is dense (~5,500–6,000 rows/yr); 2020 has 2,941 rows, 2021 has 1,457, 2022 has 1 |
| Frequency | **Quarterly** CGWB rounds: Jan, May (pre-monsoon), Aug (monsoon), Nov (post-monsoon). Dates are nominal round dates (e.g. `-01-04`, `-05-14`, `-08-24`, `-11-04`) |
| Variable | `currentlevel` = depth to water, m below ground (0–111.5 m; median 5.45 m). `level_diff` = change since the previous record (checked: identical to diff(currentlevel)) |
| Coordinates | Complete (lat 11.63–18.29, lon 74.13–78.53) |
| Quality issue fixed | 880 rows dated `2013-01-01` duplicate the real `2013-01-04` round with different values, so they are treated as placeholders and dropped when a same-month record exists |
| After cleaning (`process_wells.py`) | **1,542 stations** with ≥ 16 records (≥ 4 yrs), 39,052 station-months; spatial-block split train 1,034 / val 257 / test 251 |

`state-groundwater-boards-changes-in-depth-to-water-level.csv` contains **no Karnataka rows** (it covers UP, Rajasthan, Telangana, Kerala, Odisha, Tamil Nadu, Chhattisgarh, Punjab and Meghalaya). It is kept, but unused.

**Consequences for the design:**
- **Anomaly baseline is 2013–2019** for wells, GRACE and ERA5-Land (`config.ANOMALY_BASELINE`), because the wells don't cover JPL's 2004–2009 baseline.
- **Well/GRACE overlap is 2013-01 → 2021**, minus the GRACE/GRACE-FO gap (2017-07 → 2018-05). Suggested temporal hold-out: 2020–2021.
- Wells constrain the model only at the four rounds per year. The PINN is continuous in time, so no interpolation is needed.
- **Missing for later phases:** ground elevation (needed to convert depth-to-water into hydraulic head for the Darcy flux term). The plan is the free Copernicus DEM GLO-90 (AWS open data, no account). Aquifer type and well depth are not in the export; CGWB aquifer maps can be added later if needed.

### 3b. Alternative: direct India-WRIS download (manual)

India-WRIS has no documented download API, and its pages block automated access, so download these by hand:

1. Go to https://indiawris.gov.in → **Groundwater → Ground Water Level**, or the **Data/Report Download** section.
2. Choose: **State = Karnataka**, **Agency = CGWB**, all districts (the form may only allow one district at a time; repeat for each), the **widest available date range**, and a report type that includes **station code, station name, latitude, longitude, date and water level (m bgl)**. The *State-wise Station Level Report* is reported to include coordinates.
3. Save every file (CSV or Excel) unchanged into `backend/data/raw/wells/`.
4. Run `python scripts/process_wells.py`. If it reports that it "could not map columns", send me the header row of one file and I'll add the column names to `COLUMN_ALIASES` in `src/aquifer_pinn/data/wells.py`.

> Optional, for later research-gap G1 validation: district-wise groundwater draft from the CGWB **Dynamic Ground Water Resources** assessments (2020, 2022, 2023, 2024). These are public PDFs and spreadsheets on cgwb.gov.in and on OpenCity mirrors (data.opencity.in).
