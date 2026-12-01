# External Dataset Inventory
> Generated: 2026-12-01T04:39:04.545280

| Key | Provider | Official URL | Status | Overlap Note |
|---|---|---|---|---|
| `A_karnataka_nwdp_telemetry` | National Water Informatics Centre (NWIC) / Karnataka GWD | https://nwdp.nwic.gov.in/en/dataset/ground-water-level-telemetry-hourly-karnataka-ground-water-department | **NOT_DOWNLOADED_INCONCLUSIVE** | Requires checking station overlap against 1,542 CGWB stations before claiming spatial independence. |
| `B_cgwb_yearbook_wris` | Central Ground Water Board / India-WRIS | https://cgwb.gov.in/en/ground-water-level-monitoring | **NOT_DOWNLOADED_INCONCLUSIVE** | Original 1,542 stations in wells_monthly.csv already have source='CGWB'. New stations must be deduplicated. |
| `C_grace_csr_rl063` | University of Texas Center for Space Research (CSR) | https://www2.csr.utexas.edu/grace/RL0603_mascons.html | **NOT_DOWNLOADED_INCONCLUSIVE** | Check reference baseline period (2004-2009 vs 2013-2019), GIA correction, and coastline leakage. |
| `D_usgs_nwis` | U.S. Geological Survey | https://waterservices.usgs.gov/docs/groundwater-levels/groundwater-levels-details/ | **NOT_DOWNLOADED_INCONCLUSIVE** | Cross-region transfer test only; does NOT validate Karnataka accuracy. |
| `E_era5_land` | Copernicus Climate Change Service (ECMWF) | https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land | **NOT_DOWNLOADED_INCONCLUSIVE** | Requires CDS API key. P - E - Q_surf - Q_subsurf is a soil-column surplus proxy, NOT direct recharge. |
