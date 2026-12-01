# Climate and neighbour feature tests (2026-12-01)

Task: simulation_ungauged, 251 held-out test wells, target dh_m. Hyperparameters picked on the validation wells only
(14 random configs per feature set); test scored once per set. No backend/data or existing report file was modified.

Downloads (in ../data_external/, outside backend/data):
- CHIRPS v2 monthly rainfall, 0.05 deg, 2011-01..2022-04, via NOAA ERDDAP (chirps20GlobalMonthlyP05). 17% of grid cells are NaN; none at well locations after nearest-valid fallback.
- NASA POWER monthly regional (0.5 x 0.625 deg): GWETROOT, GWETTOP (soil wetness), T2M, EVLAND, RH2M, 2011..2022. 10% of cells missing (coastal) for GWETROOT/EVLAND; nearest valid cell used.

Scripts: features.py, run_tests.py, run_neighbors.py, blend.py. Results: results.json, results_neighbors.json, blend_results.json.
