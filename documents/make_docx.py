from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()
# base style
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(12)
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

def h1(t):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(14)
    p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(4)
    return p
def h2(t):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(13)
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(3)
    return p
def para(t):
    p = doc.add_paragraph(t); return p
def bullet(t):
    p = doc.add_paragraph(t, style='List Bullet'); return p
def center(t, size=12, bold=False):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.font.size = Pt(size)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; return p

center("RV College of Engineering", 11)
center("Experiential Learning", 11)
center("Synopsis", 11)
center("2025-26", 11)
center("Title of the Project", 12, True)
center("Karnataka Groundwater Intelligence: A Spatial-Temporal Analytical Dashboard on Real Data", 14, True)
center("Theme: Trustworthy AI / Data-Driven Environmental Intelligence", 11)
center("Team No: (fill)", 11)

# team table
t = doc.add_table(rows=4, cols=3); t.style = 'Table Grid'
hdr = ["Sl. No.", "USN", "Name"]
for i,h in enumerate(hdr):
    t.rows[0].cells[i].text = h
    for r in t.rows[0].cells[i].paragraphs[0].runs: r.bold = True
data = [("1","1RV24CS214","Raghottam Girish Nadgoudar"),("2","1RV24CS270","Shriram M Dasappanavar"),("3","1RV24CS250","Sandesh M Patrot")]
for i,row in enumerate(data, start=1):
    for j,v in enumerate(row): t.rows[i].cells[j].text = v
center("Mentor", 11, True)
t2 = doc.add_table(rows=2, cols=4); t2.style = 'Table Grid'
for i,h in enumerate(["Name","Designation","Department","Signature"]):
    t2.rows[0].cells[i].text = h
    for r in t2.rows[0].cells[i].paragraphs[0].runs: r.bold = True
vals = ["Dr. Chethana R Murthy","Associate Professor","Computer Science and Engineering",""]
for i,v in enumerate(vals): t2.rows[1].cells[i].text = v

doc.add_page_break()

h1("1. Introduction")
para("Groundwater is the backbone of Karnataka's agriculture and rural drinking water, yet it is monitored only quarterly at 1,542 wells (Jan, May, Aug, Nov) by the Central Ground Water Board. Decisions on where to invest in recharge, where to restrict pumping and where to densify monitoring are usually taken without a unified, data-driven view of the state. This project builds an interactive, production-quality analytical dashboard over the real quarterly panel (39,052 observations, 2013-2022) and a rigorously evaluated machine-learning pipeline that predicts groundwater at wells that have never been monitored.")
para("The work has two halves. The first is research: reproduce the 0.225 baseline, decompose the variance, establish a honest ceiling for the fully-ungauged problem (Track A), and quantify the gains available from semi-gauged (Track B) and forecasting (Track C) settings. The second is engineering: a React + TypeScript + Vite dashboard (MapLibre, Three.js/R3F, ECharts, Tailwind) served by a FastAPI backend over real artifacts, with dark/light themes and zero mock data. Tracks A, B and C are kept strictly separate throughout, and every number quoted is computed on a fixed 251-well spatial test split.")

h1("2. Problem Definition")
h2("2.1 Problem Statement")
para("Given a target well that has never been observed, predict its groundwater anomaly (dh_m) from static and large-scale features alone, with no leakage from test wells into training or feature engineering. The harder question is how much better than the ~0.225 baseline is actually achievable, and where the ceiling comes from. Three properties make this awkward: the signal is overwhelmingly temporal (98.9% within-station variance), the panel is quarterly not monthly, and validation is systematically easier than the test split.")
h2("2.2 Background and Literature Review")
para("Interpolation of groundwater levels between wells is uninformative: the station-mean NSE is 0.011 because spatial variance is only 1.1%. A shared linear rainfall response fits 0.226 in-sample but 0.149-0.164 on test, while a per-station response reaches 0.765 (overfit ceiling). Adding rainfall, geology or harmonics lowers test NSE. The honest ceiling for Track A is therefore ~0.226-0.230, and the reported improvement to 0.2302 is marginal (P=0.93). The literature on semi-gauged settings often quotes an unattainable oracle (0.46 at 5 km) that uses other test wells; our strict train-only coverage is 0%/6%/20%/57% at 2/5/10/20 km.")

h1("3. Objectives")
for o in [
 "Reproduce the 0.225 baseline exactly on the 251-well spatial test split.",
 "Decompose variance (within- vs between-station) to explain the ceiling.",
 "Establish Track A (fully ungauged) ceiling and best model with CIs and ablations.",
 "Quantify legitimate semi-gauged (Track B) gains with train-only neighbours.",
 "Quantify short-term forecasting skill (Track C) at 1/2/3-month leads.",
 "Build a production dashboard (React+TS+Vite, MapLibre, Three.js/R3F, ECharts, Tailwind) over real data.",
 "Report pooled and per-well NSE, mean±std over seeds/folds, CIs, ablations — not just best seed.",
 "Keep Tracks A/B/C strictly separate; never mix them.",
]:
    bullet(o)

h1("4. Methodology")
h2("4.1 Data and Split")
para("39,052 quarterly observations across 1,542 wells (2013-2022), 30 districts, 7 aquifers. Target is dh_m = depth − station 2013-2019 baseline. Fixed 251-well spatial test split; no test-well observations in training or feature engineering. Validation is systematically easier than test and is never used for selection.")
h2("4.2 Feature Engineering")
para("13 baseline features (GRACE/static: lat, lon, elevation, aquifer, aquifer age, etc.). Ablation shows rainfall, geology and harmonics lower test NSE (overfit). Station-agnostic models score 0.149-0.166, confirming lat/lon captures part of the station-specific response (+0.05 over shared).")
h2("4.3 Models")
para("HistGBDT (baseline), CatBoost, LightGBM, ensembles (equal blend, val-weighted). For Track B: IDW neighbour features at 2/5/10/20 km under strict train-only coverage, plus in-region variants. For Track C: AR3 + GRACE + meteorology at 1/2/3-month leads, with persistence and climatology baselines.")
h2("4.4 Evaluation Protocol")
para("Pooled NSE, per-well (median) NSE, RMSE, KGE. Mean±std over seeds/folds, bootstrap CIs, paired significance tests. Ablation and regularization scans. Variance decomposition and response-transfer diagnostics to explain the ceiling.")
h2("4.5 Dashboard and API")
para("FastAPI backend exposes /api/health, /overview, /stations, /station/{id}, /station_grid, /districts, /district/{name}, /hydrogeology, /rainfall/lag, /models, /predictions, /forecast, /risk, /insights, /geo/{name}. Static assets: karnataka.geojson, aquifer.geojson (42 polygons), districts.json, station_aquifer.csv, district_daily_rain.parquet (282,206 rows, 31 districts). Frontend: React 18, TypeScript, Vite, MapLibre, R3F, ECharts, Tailwind; code-split bundles; dark/light themes.")

h1("5. Results and Discussion")
tbl = doc.add_table(rows=8, cols=5); tbl.style = 'Table Grid'
hdrs = ["Track","Model","Pooled NSE","Per-well","RMSE"]
for i,h in enumerate(hdrs):
    tbl.rows[0].cells[i].text = h
    for r in tbl.rows[0].cells[i].paragraphs[0].runs: r.bold = True
rows = [
 ("A (ungauged)","HistGBDT baseline","0.2254","0.276","2.270"),
 ("A (ungauged)","Ensemble HistGBDT+CatBoost","0.2302","0.263","2.263"),
 ("B (semi-gauged)","Semi-gauged ensemble","0.2469","0.279","2.238"),
 ("B (semi-gauged)","nb20 in-region 20 km","0.2342","0.258","2.257"),
 ("C (forecast)","AR3+GRACE+met, 1-month","0.6083","0.513","1.833"),
 ("C (forecast)","AR3+GRACE+met, 2-month","0.3589","0.265","2.340"),
 ("C (forecast)","AR3+GRACE+met, 3-month","0.112","—","—"),
]
for i,r in enumerate(rows, start=1):
    for j,v in enumerate(r): tbl.rows[i].cells[j].text = v
para("Table 5.1: Canonical test metrics (251 held-out wells). Tracks must not be compared directly.")
para("Key findings: (i) Track A ceiling ~0.226-0.230; the +0.0049 gain is marginal (P=0.93). (ii) Track B gives a significant +0.0222 (P=1.0) when neighbours are in-region. (iii) Strict train-only neighbours are coverage-limited (0.162 at 20 km). (iv) Track C skill decays to ~0 by 3 months. (v) The dashboard renders all 8 analytical sections with zero console errors over real data.")
for img,cap in [("spatial.jpg","Fig. 5.1: Spatial page — MapLibre map with colour-by and quarterly time slider."),
                ("models.jpg","Fig. 5.2: Models page — Track A/B/C leaderboard."),
                ("risk.jpg","Fig. 5.3: Risk page — composite risk ranking and bubble chart."),
                ("overview.jpg","Fig. 5.4: Overview page — statewide KPIs and anomaly vs rainfall."),
                ("forecast.jpg","Fig. 5.5: Forecast page — skill vs lead time.")]:
    try:
        doc.add_picture(img, width=Inches(6.5))
        p = doc.add_paragraph(cap); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs: r.italic = True; r.font.size = Pt(10)
    except Exception as e:
        para(f"[Image {img} not found: {e}]")

h1("6. Expected Outcomes")
for o in [
 "A reproducible research pipeline with canonical artifacts (features.parquet, final_eval.json, final_test_predictions.csv).",
 "An honest ceiling analysis: Track A ~0.23, Track B ~0.247, Track C ~0.61/0.36/0.11.",
 "A production dashboard served at http://127.0.0.1:8010/ with a Guide page, 8 analytical sections, real data/API, dark/light themes.",
 "A transparent, project-defined risk score with downloadable explanation.",
 "Documentation: CurrentBest.md (Parts 1-15), dashboard/README.md, documents/explanation.md.",
]:
    bullet(o)

h1("7. References")
refs = [
 "Central Ground Water Board (CGWB), India — quarterly groundwater level monitoring, Karnataka, 2013-2022.",
 "Karnataka State Natural Disaster Monitoring Centre (KSNDMC) — daily district rainfall, 2001-2025.",
 "GRACE/GRACE-FO terrestrial water storage anomalies — used as large-scale groundwater proxy.",
 "Scikit-learn HistGradientBoostingRegressor; CatBoost; LightGBM.",
 "FastAPI, Uvicorn; React, TypeScript, Vite, MapLibre GL, Three.js/R3F, ECharts, Tailwind CSS.",
 "Project artifacts: reports/research/{baseline_repro, variance_decomp, track_a_advanced, track_b_semigauged, final_eval}.json.",
]
for i,r in enumerate(refs,1):
    p = doc.add_paragraph(f"{i}. {r}")

doc.save("/Users/raghottamgirishnadgoudar/RVCE/AA EL/documents/report.docx")
print("saved")
