"""
Build both PDF and editable .docx versions of the RVCE Experiential Learning
Synopsis report for Karnataka Groundwater PINN Modeling & Intelligence.
- Font: Times New Roman throughout
- References: APA 7th edition (strictly > 2023), justified, hanging indent
- Style: Humanized engineering prose, zero em-dashes or en-dashes
"""

from pathlib import Path
import re
import subprocess
import sys

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path("/Users/raghottamgirishnadgoudar/RVCE/AA EL")
DOCS = ROOT / "documents"
ASSETS = DOCS / "report_assets"
FIG_CONV = ROOT / "reports" / "figures" / "04_loss_and_pde_convergence.png"
HTML_OUT = DOCS / "report_rvce.html"
PDF_OUT = DOCS / "Karnataka_Groundwater_PINN_Report.pdf"
DOCX_OUT = DOCS / "Karnataka_Groundwater_PINN_Report.docx"

PROJECT_TITLE = "Physics-Informed Groundwater Modeling and Spatial-Temporal Intelligence for Karnataka"


def img_uri(p: Path) -> str:
    return p.resolve().as_uri()


def assert_clean_prose(text: str) -> None:
    assert "\u2014" not in text, "Found forbidden em-dash (\\u2014)!"
    assert "\u2013" not in text, "Found forbidden en-dash (\\u2013)!"
    assert " -- " not in text, "Found forbidden double-hyphen dash!"


# ==================== SHARED REPORT CONTENT ====================

INTRO_PARAS = [
    (
        "Groundwater sustains a large share of Karnataka's agriculture and rural drinking "
        "supply, yet state monitoring remains sparse in time and space. The Central Ground "
        "Water Board (CGWB) tracks 1,542 observation wells across 30 districts only once "
        "per quarter (January, May, August, and November). Between 2013 and 2022, that "
        "network yields 39,052 readings, leaving wide stretches of rural Karnataka "
        "unmonitored whenever decisions on recharge investment or pumping curbs are made."
    ),
    (
        "Machine learning offers a way to estimate water levels where no borewell sensor "
        "exists, or to forecast near-term declines at observed sites. Standard black-box "
        "models, however, ignore subsurface physics and often confuse static surface "
        "terrain with groundwater motion. Early in this project, a DeepONet Physics-Informed "
        "Neural Network (PINN) trained on absolute hydraulic head scored a pooled "
        "Nash-Sutcliffe Efficiency (NSE) of 0.930 on test wells. Auditing the output "
        "revealed an unsettling flaw: absolute head varies by over 1,300 metres across "
        "Karnataka purely due to ground elevation, whereas actual water-table fluctuations "
        "average under 2 metres. On temporal groundwater anomalies, that model scored -12.41 "
        "NSE, worse than predicting a flat mean."
    ),
    (
        "This project fixes those errors from the ground up and measures what is honestly "
        "achievable on real Karnataka data. First, we separate static topography from "
        "groundwater storage anomaly (dh_m), normalize partial differential equation (PDE) "
        "residuals in metres and days, and replace unstable networks with an adaptive "
        "PirateNet-PINN (R6) conditioned on terrain, monsoon-dry seasonality, and GRACE "
        "satellite anomalies. Second, we build strict, leak-free evaluation tracks "
        "separating fully ungauged spatial transfer (Track A), semi-gauged regional "
        "monitoring (Track B), and short-lead temporal forecasting (Track C)."
    ),
    (
        "Third, we test whether richer external data can lift the ungauged ceiling by "
        "cleaning and auditing 5.64 million six-hourly NWIC telemetry records, daily "
        "district rainfall gauges, and CGWB aquifer maps. Finally, we wrap every verified "
        "prediction, map layer, and audit table into a production React and FastAPI "
        "intelligence dashboard that refuses to blend incompatible tracks or hide negative "
        "results. Section 2 states the problem, Section 3 sets concrete targets, Section 4 "
        "details the physics and ML design, and Section 5 reports the measured numbers "
        "alongside the empirical ceilings."
    ),
]

PROB_21_PARAS = [
    (
        "Given sparse quarterly CGWB well measurements, Digital Elevation Model (DEM) "
        "topography, GRACE satellite mass anomalies, and meteorological records, the "
        "system must predict local groundwater head anomaly (dh_m) across unseen stations "
        "and short future horizons while respecting physical mass conservation."
    ),
    (
        "Three properties of the Karnataka data make this difficult. First, 98.9% of "
        "variance in dh_m lies within stations over time rather than between stations, so "
        "spatial interpolation alone fails (station-mean NSE is 0.011). Second, CGWB "
        "sampling is quarterly rather than daily, and local pumping creates sub-kilometre "
        "noise: two wells at the same coordinates correlate at only r = 0.331 month by "
        "month, capping any purely spatial-temporal predictor near NSE 0.33. Third, "
        "validation stations are systematically easier to fit than test stations by roughly "
        "0.08 NSE, making test-set tuning an immediate overfitting trap."
    ),
    (
        "The project must therefore deliver three isolated capabilities: predict dh_m on "
        "251 spatially held-out wells with physically bounded PDE residuals, benchmark "
        "whether gradient-boosted trees or external telemetry surpass the PINN without data "
        "leakage, and serve all verified outputs through an honest interactive dashboard."
    ),
]

PROB_22_PARAS = [
    (
        "Recent groundwater deep learning studies highlight the gap between local memory "
        "and spatial transfer. Heudorfer et al. (2024) showed that global entity-aware LSTMs "
        "drop sharply when evaluated on spatially out-of-sample wells compared with "
        "in-sample fits. Kunz et al. (2025) benchmarked seasonal predictions over thousands "
        "of wells and emphasized that past groundwater history drives short-lead scores. "
        "Ohmer and Liesch (2026) directly challenged the idea that global multi-site models "
        "always beat local single-well models, showing wide performance gaps on dissimilar "
        "aquifers when target history is withheld."
    ),
    (
        "Surrogate and mapping papers reporting NSE above 0.90 address very different "
        "problems. Wei et al. (2026) achieved high grid NSE with SRR-LSTM, yet they trained "
        "on historical groundwater inputs as a fast emulator for a dense 1 km SWAT-MODFLOW "
        "simulator rather than blind field observations. Pourmorad et al. (2026) reached "
        "0.926 with TriFusion-Karst by regressing static geo-environmental favourability "
        "indices using 13 geological layers rather than quarterly time-series anomalies. "
        "Nationally, Central Ground Water Board (2025) reports 10.8% over-exploited "
        "assessment blocks concentrated in stressed belts including parts of Karnataka, "
        "underscoring why local tools matter."
    ),
    (
        "On the physics side, standard deep PINNs suffer gradient pathologies in higher "
        "derivatives. Wang et al. (2024) introduced PirateNets with zero-initialized "
        "adaptive residual gates so deep coordinate networks start effectively shallow and "
        "deepen smoothly. Mamud et al. (2024) proved that uncalibrated PINNs accumulate "
        "substantial local and global mass-balance errors. Ji et al. (2024), Secci et al. "
        "(2024), and Gong and Zha (2025) introduced disentangled error terms, transient "
        "unconfined formulations, and parameter-state coupling for subsurface flow. Our "
        "design adapts PirateNets and explicit discrepancy bounds directly to sparse "
        "Karnataka borewells."
    ),
]

OBJECTIVES = [
    (
        "Eliminate target mismatch and split leakage.",
        " Predict groundwater storage anomaly (dh_m relative to each well's 2013 to 2019 "
        "baseline) on strictly disjoint spatial splits (1,034 train, 257 validation, 251 "
        "test stations), and keep Track A (ungauged), Track B (semi-gauged), and Track C "
        "(gauged forecasting) separated in every metric file and UI view."
    ),
    (
        "Build a physically scaled PirateNet-PINN (R6).",
        " Replace the broken DeepONet prototype with a PirateNet coordinate network that "
        "computes spatial derivatives in physical metres and days, removes PDE clamping, "
        "uses smooth C2 quintic DEM and GRACE interpolation, and models seasonal monsoon "
        "recharge and dry-season pumping explicitly."
    ),
    (
        "Diagnose the true empirical skill ceiling.",
        " Decompose anomaly variance into spatial versus temporal components, compute "
        "colocated-well correlation limits, and test 5.64 million NWIC six-hourly "
        "telemetry records plus NASA POWER weather and CGWB aquifer polygons under strict "
        "spatial holdouts."
    ),
    (
        "Benchmark against tabular ensembles with statistical rigor.",
        " Compare 5-seed PirateNet-PINN runs against LSTM, XGBoost, HistGradientBoosting, "
        "CatBoost, LightGBM, and stacked blends using pooled NSE, per-well median NSE, "
        "RMSE, KGE, and 1,000-sample paired station bootstraps."
    ),
    (
        "Automate verification through an independent audit suite.",
        " Maintain a standalone pytest suite checking coordinate overlap, finite-difference "
        "versus autograd derivatives, Richardson PDE mass conservation, synthetic twin "
        "identifiability, and multi-seed stability."
    ),
    (
        "Deliver a transparent interactive intelligence platform.",
        " Ship a FastAPI backend and React plus TypeScript dashboard presenting real "
        "parquet, CSV, and GeoJSON outputs across eight analytical views with explicit "
        "guardrails against misreading quarterly data or track scores."
    ),
]

OBJECTIVE_OUTRO = (
    "Two boundaries are stated upfront to keep claims honest. First, the ungauged "
    "ceiling near NSE 0.23 to 0.33 comes from real sub-kilometre well heterogeneity rather "
    "than lack of optimizer tuning; we report null experiments and negative transfers "
    "rather than dropping features or cherry-picking seeds. Second, the project-defined "
    "district risk score is a standardized analytical composite, not an official CGWB "
    "regulatory status."
)

# Strictly APA 7th edition, alphabetical by first author surname, > 2023 only
APA_REFERENCES = [
    (
        "Central Ground Water Board. (2025). ",
        "National compilation on dynamic ground water resources of India, 2025",
        ". Ministry of Jal Shakti, Government of India."
    ),
    (
        "Gong, X., & Zha, Y.-Y. (2025). Physics-informed neural network with enhanced "
        "parameter-state coupling for inverse modeling of unsaturated flow in heterogeneous soils. ",
        "Water Resources Research",
        ", 61(9). https://doi.org/10.1029/2025WR040040"
    ),
    (
        "Heudorfer, B., Liesch, T., & Broda, S. (2024). On the challenges of global "
        "entity-aware deep learning models for groundwater level prediction. ",
        "Hydrology and Earth System Sciences",
        ", 28, 525-543."
    ),
    (
        "Ji, Y. Z., Zha, Y. Y., Yeh, T. C. J., Shi, L. S., & Wang, Y. L. (2024). "
        "Groundwater inverse modeling: Physics-informed neural network with disentangled "
        "constraints and errors. ",
        "Journal of Hydrology",
        ", 640, 131703. https://doi.org/10.1016/j.jhydrol.2024.131703"
    ),
    (
        "Kunz, S., Schulz, A., Wetzel, M., N\u00f6lscher, M., Chiaburu, T., Biessmann, F., "
        "& Broda, S. (2025). Towards a global spatial machine learning model for seasonal "
        "groundwater level predictions in Germany. ",
        "Hydrology and Earth System Sciences",
        ", 29, 3405-3433."
    ),
    (
        "Mamud, M. L., Mudunuru, M. K., Karra, S., & Ahmmed, B. (2024). Quantifying local "
        "and global mass balance errors in physics-informed neural networks. ",
        "Scientific Reports",
        ", 14(1), 15541."
    ),
    (
        "Ohmer, M., & Liesch, T. (2026). Never train a deep learning model on a single well? "
        "Revisiting training strategies for groundwater level prediction. ",
        "Hydrology and Earth System Sciences",
        ", 30, 2373-2394."
    ),
    (
        "Pourmorad, S., Kabolizade, M., Ferreira, R., & Dimuccio, L. A. (2026). "
        "TriFusion-Karst: A stacked-ensemble machine learning framework for groundwater "
        "potential mapping. ",
        "Environmental Earth Sciences",
        ", 85, 461."
    ),
    (
        "Secci, D., Godoy, V. A., & G\u00f3mez-Hern\u00e1ndez, J. J. (2024). "
        "Physics-informed neural networks for solving transient unconfined groundwater flow. ",
        "Computers & Geosciences",
        ", 182, 105494."
    ),
    (
        "Wang, S., Li, B., Chen, Y., & Perdikaris, P. (2024). PirateNets: Physics-informed "
        "deep learning with residual adaptive networks. ",
        "arXiv",
        ". https://arxiv.org/abs/2402.00326"
    ),
    (
        "Wei, H., Wei, G., Yu, B., Peng, Y., Wang, M., Xu, B., Liu, S., & Li, Y. (2026). "
        "A coupled spatial reduction-reconstruction and LSTM framework (SRR-LSTM) for "
        "groundwater level prediction in large irrigation districts. ",
        "Scientific Reports",
        ". https://doi.org/10.1038/s41598-026-37618-4"
    ),
]


def build_html_and_pdf() -> None:
    apa_html_items = "\n".join(
        f'    <p class="apa-ref">{pre}<em>{ital}</em>{post}</p>'
        for pre, ital, post in APA_REFERENCES
    )
    intro_html = "\n  ".join(f"<p>{p}</p>" for p in INTRO_PARAS)
    p21_html = "\n  ".join(f"<p>{p}</p>" for p in PROB_21_PARAS)
    p22_html = "\n  ".join(f"<p>{p}</p>" for p in PROB_22_PARAS)
    obj_html = "\n    ".join(f"<li><strong>{b}</strong>{rest}</li>" for b, rest in OBJECTIVES)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{PROJECT_TITLE}</title>
<style>
  @page {{
    size: A4;
    margin: 22mm 21mm 20mm 21mm;
    @top-center {{
      content: "{PROJECT_TITLE}";
      font-family: "Times New Roman", Times, serif;
      font-style: italic;
      font-size: 9pt;
      color: #222;
      border-bottom: 0.6pt solid #222;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
      width: 100%;
      vertical-align: bottom;
    }}
    @bottom-left {{
      content: "RV College of Engineering";
      font-family: "Times New Roman", Times, serif;
      font-size: 9pt;
      color: #222;
      border-top: 0.6pt solid #222;
      padding-top: 3pt;
      margin-top: 4pt;
      vertical-align: top;
    }}
    @bottom-center {{
      content: "2025-26";
      font-family: "Times New Roman", Times, serif;
      font-size: 9pt;
      color: #222;
      border-top: 0.6pt solid #222;
      padding-top: 3pt;
      margin-top: 4pt;
      vertical-align: top;
    }}
    @bottom-right {{
      content: "Page No. " counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 9pt;
      color: #222;
      border-top: 0.6pt solid #222;
      padding-top: 3pt;
      margin-top: 4pt;
      vertical-align: top;
    }}
  }}

  @page :first {{
    margin: 22mm 22mm 20mm 22mm;
    @top-left {{ content: ""; border: none; }}
    @top-center {{ content: ""; border: none; }}
    @top-right {{ content: ""; border: none; }}
    @bottom-left {{ content: ""; border: none; }}
    @bottom-center {{ content: ""; border: none; }}
    @bottom-right {{ content: ""; border: none; }}
  }}

  * {{ box-sizing: border-box; }}

  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 11.2pt;
    line-height: 1.44;
    color: #111;
    margin: 0;
    padding: 0;
  }}

  .page-break {{
    break-after: page;
    page-break-after: always;
  }}

  /* Cover */
  .cover {{ text-align: center; padding-top: 4pt; }}
  .cover-inst {{ font-size: 16pt; font-weight: 700; line-height: 1.3; margin: 0; }}
  .cover-sub1 {{ font-size: 14.5pt; font-weight: 700; line-height: 1.3; margin: 2pt 0 0; }}
  .cover-sub2 {{ font-size: 13.5pt; font-weight: 700; line-height: 1.3; margin: 2pt 0 0; }}
  .cover-year {{ font-size: 11pt; font-weight: 700; margin: 3pt 0 16pt; }}
  .crest-wrap {{ margin: 4pt auto 20pt; }}
  .cover-label {{ font-size: 13.5pt; font-weight: 700; margin: 0 0 8pt; }}
  .cover-title {{
    font-size: 14.5pt; font-weight: 700; color: #8f0000;
    line-height: 1.35; margin: 0 auto 20pt; max-width: 92%;
  }}
  .cover-meta {{
    text-align: left; font-size: 11.5pt; font-weight: 700;
    line-height: 1.8; margin: 0 0 16pt;
  }}
  .cover-sec-hdr {{ font-size: 11.5pt; font-weight: 700; text-align: center; margin: 10pt 0 8pt; }}
  table.cover-tbl {{
    width: 94%; margin: 0 auto 20pt; border-collapse: collapse; font-size: 11pt;
  }}
  table.cover-tbl th, table.cover-tbl td {{ border: 0.9pt solid #111; padding: 5.5pt 8pt; }}
  table.cover-tbl th {{ font-weight: 700; text-align: center; }}
  .mentor-grid {{
    width: 94%; margin: 6pt auto 0; text-align: left; font-size: 11pt; line-height: 1.75;
  }}
  .mentor-grid td {{ padding: 1.5pt 6pt 1.5pt 0; vertical-align: top; }}
  .mentor-k {{ font-weight: 700; width: 108pt; }}
  .mentor-v {{ font-weight: 700; }}

  /* Headings */
  h1 {{ font-size: 14pt; font-weight: 700; margin: 2pt 0 8pt; text-align: left; color: #000; }}
  h2 {{ font-size: 12pt; font-weight: 700; margin: 9pt 0 5pt; text-align: left; color: #000; }}

  p {{
    margin: 0 0 6pt;
    text-align: justify;
    text-indent: 22pt;
    hyphens: none;
  }}
  p.no-indent {{ text-indent: 0; }}

  ol.obj-list {{ margin: 4pt 0 8pt 20pt; padding: 0; }}
  ol.obj-list li {{ margin: 0 0 5.5pt; text-align: justify; padding-left: 2pt; }}
  ul.out-list {{ margin: 5pt 0 7pt 20pt; padding: 0; }}
  ul.out-list li {{ margin: 0 0 6pt; text-align: justify; padding-left: 2pt; }}

  /* Justified APA references with hanging indent */
  p.apa-ref {{
    text-align: justify;
    text-indent: -24pt;
    padding-left: 24pt;
    margin: 0 0 6.5pt;
    font-size: 10.6pt;
    line-height: 1.42;
  }}

  code {{ font-family: "Times New Roman", Times, serif; font-style: italic; font-size: 10.6pt; }}
  .math-eq {{
    text-align: center; font-family: "Times New Roman", Times, serif; font-style: italic;
    font-size: 10.8pt; margin: 5pt 0 7pt; text-indent: 0;
  }}

  /* Data tables */
  table.data-tbl {{
    width: 100%; border-collapse: collapse; margin: 3pt 0 3pt;
    font-size: 8.3pt; line-height: 1.24;
  }}
  table.data-tbl th, table.data-tbl td {{ border: 0.7pt solid #222; padding: 2.4pt 4pt; }}
  table.data-tbl th {{ font-weight: 700; text-align: center; background: #f6f7f9; }}
  table.data-tbl td.num {{ text-align: center; }}
  .tbl-cap {{ text-align: center; font-style: italic; font-size: 9pt; margin: 1.5pt 0 5pt; text-indent: 0; }}

  .fig-box {{ text-align: center; margin: 6pt 0 6pt; }}
  .fig-cap {{
    text-align: center; font-style: italic; font-size: 8.8pt; line-height: 1.24;
    margin: 2.5pt auto 4pt; max-width: 96%; text-indent: 0;
  }}
  .two-col {{ display: flex; gap: 8pt; align-items: flex-start; margin: 3pt 0 0; }}
  .col-half {{ flex: 1; text-align: center; }}
  .col-half img {{
    width: 100%; max-height: 122pt; object-fit: contain;
    border: 0.5pt solid #ccc; border-radius: 2pt;
  }}
  .ss-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8pt; margin: 6pt 0 2pt; }}
  .ss-card {{ text-align: center; }}
  .ss-card img {{
    width: auto; max-width: 100%; height: 158pt;
    border: 0.6pt solid #333; border-radius: 2pt;
  }}
  .ss-cap {{
    font-style: italic; font-size: 8.5pt; line-height: 1.24;
    margin: 2.5pt 0 0; text-align: center; text-indent: 0;
  }}
</style>
</head>
<body>

<!-- PAGE 1: COVER -->
<div class="cover page-break">
  <div class="cover-inst">RV College of Engineering</div>
  <div class="cover-sub1">Experiential Learning</div>
  <div class="cover-sub2">Synopsis</div>
  <div class="cover-year">2025-26</div>

  <div class="crest-wrap">
    <img src="{img_uri(ASSETS / 'crest.png')}" style="width:94pt;height:94pt;" alt="RVCE Emblem">
  </div>

  <div class="cover-label">Title of the Project</div>
  <div class="cover-title">
    Physics-Informed Groundwater Modeling and<br>
    Spatial-Temporal Intelligence for Karnataka
  </div>

  <div class="cover-meta">
    Theme: Trustworthy AI: Environmental Systems and Scientific Machine Learning<br>
    Team No:
  </div>

  <div class="cover-sec-hdr">Team Details</div>
  <table class="cover-tbl">
    <tr>
      <th style="width:14%;">Sl.No.</th>
      <th style="width:28%;">USN</th>
      <th style="width:58%;">Name</th>
    </tr>
    <tr>
      <td style="text-align:center;">1</td>
      <td style="text-align:center;">1RV24CS214</td>
      <td style="text-align:center;">Raghottam Girish Nadgoudar</td>
    </tr>
    <tr>
      <td style="text-align:center;">2</td>
      <td style="text-align:center;">1RV24CS270</td>
      <td style="text-align:center;">Shriram M Dasappanavar</td>
    </tr>
    <tr>
      <td style="text-align:center;">3</td>
      <td style="text-align:center;">1RV24CS250</td>
      <td style="text-align:center;">Sandesh M Patrot</td>
    </tr>
  </table>

  <div class="cover-sec-hdr">Mentor</div>
  <table class="mentor-grid">
    <tr><td class="mentor-k">Name:</td><td class="mentor-v">Dr. Chethana R Murthy</td><td></td></tr>
    <tr><td class="mentor-k">Designation:</td><td class="mentor-v">Associate Professor</td><td></td></tr>
    <tr>
      <td class="mentor-k">Department:</td>
      <td class="mentor-v">Computer Science and Engineering</td>
      <td class="mentor-v" style="text-align:right; padding-left:20pt;">Signature</td>
    </tr>
  </table>
</div>

<!-- PAGE 2: 1. INTRODUCTION -->
<div class="page-break">
  <h1>1. Introduction</h1>
  {intro_html}
</div>

<!-- PAGE 3: 2. PROBLEM DEFINITION -->
<div class="page-break">
  <h1>2. Problem Definition</h1>
  <h2>2.1 Problem Statement</h2>
  {p21_html}
  <h2>2.2 Background and Literature Review</h2>
  {p22_html}
</div>

<!-- PAGE 4: 3. OBJECTIVES -->
<div class="page-break">
  <h1>3. Objectives</h1>
  <p>The work tracks six concrete engineering and research goals. Each objective maps to a runnable script, an automated check in <code>tests/</code>, or a section of the delivered dashboard.</p>
  <ol class="obj-list">
    {obj_html}
  </ol>
  <p>{OBJECTIVE_OUTRO}</p>
</div>

<!-- PAGE 5: 4. METHODOLOGY (1/3) -->
<div class="page-break">
  <h1>4. Methodology</h1>
  <h2>4.1 Data Architecture and Audit Corrections</h2>
  <p>The primary panel contains 39,052 quarterly observations across 1,542 CGWB stations (January 2013 to April 2022), alongside 6 valid GRACE mascons, a 0.05-degree DEM (<code>dem_karnataka_005deg.nc</code>), 5.64 million raw NWIC six-hourly telemetry readings (2018 to 2026), NASA POWER 0.5-degree daily meteorology, 282,206 district-day gauge rainfall records, and 42 CGWB principal aquifer polygons.</p>
  <p>An early audit exposed five critical bugs in the initial R5a DeepONet-PINN pipeline: (1) training on absolute <code>head_m</code> caused the network to spend capacity learning elevation topography rather than aquifer dynamics; (2) clamping PDE loss at 0.5 killed physics gradients, leaving true normalized PDE residual RMSE at 1,441.6; (3) summing derivatives directly over normalized <code>lat_n</code> and <code>lon_n</code> introduced a 2.28x spatial anisotropy distortion; (4) feeding a static GRACE matrix collapsed the branch encoder to a constant vector; and (5) learned per-station bias embeddings remained stuck at zero on unseen test stations. Figure 4.1 shows the revised R6 and multi-track pipeline designed to eliminate every one of these flaws.</p>
  <div class="fig-box">
    <img src="{img_uri(ASSETS / 'fig4_pipeline.png')}" style="width:435pt;height:auto;" alt="Pipeline Flowchart">
    <div class="fig-cap">Fig. 4.1: End-to-end physics-informed modeling, multi-track evaluation, and visualization pipeline.</div>
  </div>
</div>

<!-- PAGE 6: 4. METHODOLOGY (2/3) -->
<div class="page-break">
  <h1>4. Methodology (continued)</h1>
  <h2>4.2 PirateNet-PINN Formulation (R6)</h2>
  <p>The R6 model (<code>src/models/pirate_pinn.py</code>) predicts groundwater anomaly <code>dh(x, y, t)</code> in normalized units using training-split statistics only. Spatial coordinates are converted into physical kilometres scaled by 400 km, accounting for latitude curvature via <code>cos(lat)</code> so second derivatives reflect true isotropic distances. Rather than encoding a fixed vector from all 85 GRACE months, the network interpolates GRACE anomalies locally across four lagged windows (0, 45, 90, and 180 days) together with annual seasonal harmonics and three DEM descriptors (normalized elevation, local slope, and terrain relief).</p>
  <p>A subtle failure mode discovered during verification was derivative kinks: bilinear DEM sampling and piecewise-linear time interpolation produced discontinuous second derivatives during PDE checks. Replacing both with C2-smooth quintic smoothstep interpolation eliminated all second-order discontinuities.</p>
  <p>The backbone maps multi-scale random Fourier features (spatial bandwidths 1.0, 3.0, and 8.0, plus low-frequency space-time features) through three <code>PirateBlock</code> layers of width 128 using SiLU activations and two gating projections <code>U</code> and <code>V</code>. Each block blends its nonlinear output with its identity shortcut via a trainable scalar <code>alpha</code> initialized to zero, letting the network begin shallow and deepen smoothly. During training, spatial coordinates are perturbed by 30 km Gaussian jitter (chosen via validation over 10 to 100 km) because unregularized coordinate networks memorize training stations within 50 iterations.</p>
  <p>Physics regularization enforces the metric-scaled 2D linearized Boussinesq equation in physical units:</p>
  <div class="math-eq">
    r(x, y, t) = [ S<sub>y</sub>(x,y) (&part;h/&part;t) - T(x,y) (&part;&sup2;h/&part;X&sup2; + &part;&sup2;h/&part;Y&sup2;) - (R(x,y,t) - P(x,y,t) + E(x,y,t)) ] / F<sub>0</sub>
  </div>
  <p class="no-indent">where <code>F_0 = 0.1 mm/day</code> fixes a physical flux scale, <code>S_y in [0.005, 0.05]</code>, and <code>T in [5, 500] m^2/day</code>. Recharge <code>R</code> follows a von Mises monsoon pulse modulated by regional GRACE, while pumping <code>P</code> follows an orthogonal dry-season pulse, removing the exact additive nullspace between recharge and pumping. A bounded discrepancy term <code>E(x,y,t)</code> captures non-seasonal residuals and is penalized in the loss so physical fluxes cannot collapse. PDE residuals are never clamped; exponential moving averages of gradient norms balance data loss against PDE loss dynamically. When enabled, GRACE mass conservation enters as a soft Huber constraint matching mascon-mean <code>S_y * dh</code> against observed GWS anomaly divided by a learned amplification factor <code>eta</code>.</p>
  <h2>4.3 Multi-Track Benchmarks and Telemetry QA</h2>
  <p>To test whether physics helps or if spatial features dominate, we unified all comparators under a strict single scorer (<code>src/training/protocol_eval.py</code>). In Track A (fully ungauged), 5-seed PirateNet-PINN (both PDE-only and PDE+GRACE) is compared against stored LSTM and XGBoost baselines as well as re-tuned HistGBDT, CatBoost, LightGBM, and validation-weighted blends on 13 GRACE and coordinate features. We also ran a 180-configuration regularization scan, response-function transfer, spatial kriging of coefficients, and synthetic PINN pretraining across 20 simulated networks.</p>
</div>

<!-- PAGE 7: 4. METHODOLOGY (3/3) -->
<div class="page-break">
  <h1>4. Methodology (continued)</h1>
  <p>For Track B (semi-gauged), we computed inverse-distance weighted (IDW) neighbor fields at radii of 2, 5, 10, and 20 km under both strict train-only neighbors and an in-region monitoring assumption. For Track C (gauged forecasting), we trained AR(3) autoregressive models coupled with GRACE and NASA POWER meteorology across 1 to 12 month horizons on cleaned time series.</p>
  <p>External NWIC telemetry (5,635,222 raw six-hourly rows across 2,072 station codes from 2018 to 2026) required strict quality control in <code>src/data/telemetry.py</code>. Before cleaning, 8.8% of month-to-month jumps exceeded 5 m, 4.7% of rows were duplicated, and 2026 exports switched date formats while truncating at 1,000,000 rows. Function <code>clean_monthly3</code> filters months with fewer than 60 readings, drops single-month spikes, splits series rather than bridging across datum jumps larger than 8 m, and keeps segments of at least 18 months, yielding 786 clean segments (27,927 station-months) for empirical ceiling and forecast testing.</p>
  <h2>4.4 Automated Validation Suite and Intelligence Console</h2>
  <p>A standalone pytest suite under <code>tests/</code> verifies the pipeline without trusting project training code. Suite <code>test_01</code> confirms zero station overlap and a 16.3 km median test-to-train distance. Suite A compares PyTorch autograd against finite differences; Suite B validates PDE residuals using independent Richardson finite differences across finite-volume regimes; Suite C checks SHA-256 dataset hashes and baseline reproduction; Suite D runs 10 synthetic twin noise-sweep scenarios plus SVD identifiability; and Suite H checks 5-seed determinism and statistical confidence via 1,000 paired station-level bootstrap resamples.</p>
  <p>The analytical frontend and API live in <code>dashboard/</code>. A FastAPI server (<code>dashboard/backend/app.py</code>) loads the engineered feature panel (39,052 rows by 59 columns), simplified Karnataka and 42 CGWB aquifer GeoJSON boundaries, and 282,206 rows of precomputed district daily rainfall, exposing 15 REST endpoints alongside the built React 18 and TypeScript single-page application. MapLibre GL renders 2D geospatial stations, React Three Fiber renders an optional 3D depth field, and ECharts powers all analytical plots across eight views (Overview, Spatial, Temporal, Hydrogeology, Rainfall, Models, Forecast, and Risk) plus a plain-language Guide page. A separate lightweight training monitor (<code>src/dashboard/server.py</code>) reads live process heartbeats to display active progress and ETA during training runs.</p>
</div>

<!-- PAGE 8: 5. RESULTS AND DISCUSSION (1/2) -->
<div class="page-break">
  <h1>5. Results and Discussion</h1>
  <p style="font-size:10pt; margin-bottom:4pt;">Every simulation score below is measured strictly on the 251 spatially held-out CGWB test stations (6,351 rows) using groundwater anomaly <code>dh_m</code> as target. Results for Track C use observed target-well histories and are never mixed into Tracks A or B.</p>

  <table class="data-tbl">
    <tr>
      <th>Track</th><th>Model / Configuration</th><th>Pooled NSE</th><th>Per-Well Med.</th><th>RMSE (m)</th><th>Notes / Physics Gate</th>
    </tr>
    <tr>
      <td>A (ungauged)</td><td>Climatology Regional / XGBoost (sim)</td>
      <td class="num">0.082 / 0.148</td><td class="num">0.037 / 0.168</td><td class="num">2.470 / 2.380</td><td>Stored baselines</td>
    </tr>
    <tr>
      <td>A (ungauged)</td><td>LSTM (stored baseline)</td>
      <td class="num">0.1853</td><td class="num">0.1945</td><td class="num">2.3276</td><td>Previous deep-learning best</td>
    </tr>
    <tr>
      <td>A (ungauged)</td><td>R6 PirateNet-PINN (PDE + GRACE, 5 seeds)</td>
      <td class="num">0.196 &plusmn; 0.005</td><td class="num">0.243 &plusmn; 0.014</td><td class="num">2.312 &plusmn; 0.007</td><td>PDE RMSE 0.709 (&lt; 1.0 PASS)</td>
    </tr>
    <tr>
      <td>A (ungauged)</td><td><strong>R6 PirateNet-PINN (PDE-only, 5 seeds)</strong></td>
      <td class="num"><strong>0.207 &plusmn; 0.004</strong></td><td class="num"><strong>0.258 &plusmn; 0.015</strong></td><td class="num"><strong>2.297 &plusmn; 0.006</strong></td><td>Beats LSTM (+0.025 pooled CI excl. 0)</td>
    </tr>
    <tr>
      <td>A (ungauged)</td><td>HistGBDT / CatBoost (5-seed base)</td>
      <td class="num">0.2252 / 0.2259</td><td class="num">0.274 / 0.257</td><td class="num">2.270 / 2.269</td><td>13 GRACE + static features</td>
    </tr>
    <tr>
      <td>A (ungauged)</td><td><strong>Ensemble: HistGBDT + CatBoost</strong></td>
      <td class="num"><strong>0.2302</strong></td><td class="num"><strong>0.2630</strong></td><td class="num"><strong>2.2625</strong></td><td>KGE 0.188; +0.0049 vs HistGBDT (P=0.93)</td>
    </tr>
    <tr>
      <td>B (semi-gauged)</td><td><strong>Blend: HistGBDT + CatBoost + nb20</strong></td>
      <td class="num"><strong>0.2469</strong></td><td class="num"><strong>0.2789</strong></td><td class="num"><strong>2.2378</strong></td><td>KGE 0.247; +0.0222 CI [+0.013,+0.033]</td>
    </tr>
    <tr>
      <td>C (forecast)</td><td>AR3 + GRACE + met (1m / 2m / 3m)</td>
      <td class="num">0.608 / 0.359 / 0.112</td><td class="num">0.513 / 0.265 / -0.04</td><td class="num">1.833 / 2.340 / -</td><td>Gauged NWIC series (2022 to 2026)</td>
    </tr>
  </table>
  <div class="tbl-cap">Table 5.1: Canonical test-split metrics across Tracks A, B, and C (target: dh_m). Tracks use different inputs and are separated.</div>

  <table class="data-tbl">
    <tr><th>Diagnostic / Ablation Experiment</th><th>Measured Result</th><th>Physical / Statistical Verdict</th></tr>
    <tr>
      <td>R6 Gate Run (<code>20261201-013717_r6_final_s2</code>)</td>
      <td class="num">PDE RMSE 0.69; Sy 0.0076 to 0.0217; monsoon/dry 6.85</td>
      <td>54 passed, 2 skipped, 0 failed in full pytest gate</td>
    </tr>
    <tr>
      <td>R6 GRACE Coupling (water depth)</td>
      <td class="num">Storage corr 0.62; amplification eta = 3.76</td>
      <td>Soft Huber passes; hard GRACE loss drops val NSE to 0.10</td>
    </tr>
    <tr>
      <td>Shared Protocol Exp 1 to 3 (blend / synth / mascon)</td>
      <td class="num">Blend 0.228; synth 0.205; mascon w=0.8 drops to 0.180</td>
      <td>No gain outside bootstrap noise; mascon loss hurts skill</td>
    </tr>
    <tr>
      <td>Feature Ablations (POWER met, gauge rain, geology)</td>
      <td class="num">+met 0.217; +rain 0.181; +static 0.217 vs base 0.225</td>
      <td>Extra covariates overfit train stations and lower test NSE</td>
    </tr>
    <tr>
      <td>NWIC Telemetry Transfer &amp; Colocated Ceiling</td>
      <td class="num">24% covered (&lt;5 km); ceiling 0.220; CGWB r = 0.331</td>
      <td>Transfer NSE 0.175 vs 0.177 base; empirical limit ~0.33</td>
    </tr>
  </table>
  <div class="tbl-cap">Table 5.2: Independent physics validation, ablation tests, and empirical data-ceiling diagnostics.</div>

  <div class="two-col">
    <div class="col-half">
      <img src="{img_uri(ASSETS / 'fig_nse_comparison.png')}" alt="NSE comparison chart">
      <div class="fig-cap">Fig. 5.1: Model pooled and per-well median NSE against the empirical colocated-well ceiling (r = 0.33).</div>
    </div>
    <div class="col-half">
      <img src="{img_uri(FIG_CONV)}" alt="R6 convergence plot">
      <div class="fig-cap">Fig. 5.2: R6 PirateNet-PINN training trajectory showing unclamped PDE convergence and validation NSE ~0.30.</div>
    </div>
  </div>
</div>

<!-- PAGE 9: 5. RESULTS AND DISCUSSION (2/2) -->
<div class="page-break">
  <h1>5. Results and Discussion (continued)</h1>
  <p>Three clear lessons emerge from Table 5.1 and Table 5.2. First, fixing the R5a target bug and coordinate scaling allows the R6 PirateNet-PINN to beat the stored LSTM baseline reliably: on 5-seed paired station bootstraps, R6 PDE-only improves pooled NSE by +0.025 (95% CI [+0.008, +0.042]) and per-well median NSE by +0.068 ([+0.029, +0.108]) while satisfying the normalized Boussinesq PDE threshold (0.69 &lt; 1.0) and producing a physically realistic 6.85x monsoon-to-dry recharge ratio.</p>
  <p>Second, tree ensembles (HistGBDT + CatBoost reaching 0.2302) sit slightly above the PINN (0.207) on pooled NSE because axis-aligned splits fit local spatial clusters without coordinate smoothing, yet both models converge near the true information limit. Variance decomposition proves 98.9% of anomaly variance is temporal, while two CGWB wells at the same location correlate at only r = 0.331. Furthermore, adding 5.64 million NWIC telemetry records or daily district rainfall degrades or fails to beat the base feature set because unmonitored test wells lie a median 18.1 km away and exhibit site-specific pumping amplitudes. Significant gains arrive only when in-region same-month neighbors are available (Track B: 0.2469, P = 1.00) or when forecasting with a station's own history (Track C: 0.608 at 1 month, decaying by month 3).</p>

  <div class="ss-grid">
    <div class="ss-card">
      <img src="{img_uri(ASSETS / 'ss_overview.jpg')}" alt="Overview dashboard view">
      <div class="ss-cap">Fig. 5.3: Executive overview view displaying statewide well counts, anomaly trends, and rainfall coupling.</div>
    </div>
    <div class="ss-card">
      <img src="{img_uri(ASSETS / 'ss_models.jpg')}" alt="Models leaderboard view">
      <div class="ss-cap">Fig. 5.4: Model intelligence centre enforcing strict separation across Tracks A, B, and C on 251 test wells.</div>
    </div>
    <div class="ss-card">
      <img src="{img_uri(ASSETS / 'ss_forecast.jpg')}" alt="Forecast view">
      <div class="ss-cap">Fig. 5.5: Track C short-term forecasting studio illustrating rapid skill decay beyond 2-month leads.</div>
    </div>
    <div class="ss-card">
      <img src="{img_uri(ASSETS / 'ss_risk.jpg')}" alt="Risk intelligence view">
      <div class="ss-cap">Fig. 5.6: Composite district risk view combining decline trend, mean depth, and monitoring gap.</div>
    </div>
  </div>
</div>

<!-- PAGE 10: 6. EXPECTED OUTCOMES -->
<div class="page-break">
  <h1>6. Expected Outcomes</h1>
  <p>The repository delivers reproducible research code, audited benchmark artifacts, and a live intelligence application rather than a slide-only prototype. Every number stated in Section 5 can be regenerated from the checked-in scripts and data files.</p>
  <ul class="out-list">
    <li><strong>A physically sound PINN baseline (R6).</strong> Switching from topography-dominated absolute head to anomaly <code>dh_m</code> with C2 interpolation and unclamped gradient-balanced residuals yields 54 passing validation tests, physically plausible specific yield (0.0076 to 0.0217), and statistically significant improvement over the prior LSTM baseline.</li>
    <li><strong>An honest ceiling benchmark across three separate tracks.</strong> By proving the colocated-well ceiling (<code>r = 0.331</code>) and evaluating 200+ tabular, kriging, synthetic-pretraining, and NWIC telemetry configurations, the project establishes defensible reference marks: Track A at 0.230 pooled NSE, Track B at 0.247 with regional network context, and Track C at 0.608 for 1-month gauged forecasts.</li>
    <li><strong>Cleaned national telemetry and climate pipelines.</strong> Function <code>clean_monthly3</code> turns 5.64 million noisy NWIC readings into 786 verified station-segments (27,927 station-months) free of logger datum-jump artefacts, paired with precomputed district daily rainfall and CGWB aquifer overlays.</li>
    <li><strong>An interactive, guardrail-enforced intelligence console.</strong> The FastAPI and React/TypeScript application serves eight analytical modules and an interactive Guide at <code>http://127.0.0.1:8010/</code>, keeping quarterly observations distinct from daily rain and warning users against cross-track comparisons or treating the composite risk score as an official government classification.</li>
    <li><strong>Clear guidance for future field impact.</strong> Because unmonitored prediction hits a sub-kilometre pumping noise floor, further ungauged hyperparameter search will not move Karnataka NSE to 0.45. Meaningful operational progress requires instrumenting currently unmonitored target wells (enabling Track B/C updates) and integrating finer local pumping or lithology records where available.</li>
  </ul>
</div>

<!-- PAGE 11: 7. REFERENCES -->
<div class="page-break">
  <h1>7. References</h1>
  {apa_html_items}
</div>

<!-- PAGE 12: REPOSITORY QR -->
<div style="text-align:center; padding-top:95pt;">
  <h1 style="text-align:center; font-size:15pt; margin-bottom:22pt;">Scan to open the repository</h1>
  <div style="margin:0 auto 18pt;">
    <img src="{img_uri(ASSETS / 'repo_qr.png')}" style="width:170pt;height:170pt;" alt="Repository QR Code">
  </div>
  <p class="no-indent" style="text-align:center; font-size:10.5pt; margin:0 auto 18pt;">
    https://github.com/Shriram-M-D/Physics-Informed-Neural-Network
  </p>
  <p style="text-align:justify; text-indent:0; font-size:11pt; max-width:88%; margin:0 auto;">
    Code, training scripts, evaluation results, and this synopsis are kept in the same repository. The PirateNet-PINN modules, tabular benchmarks, and analytical dashboard packages live in separate folders inside it so each component can run on its own.
  </p>
</div>

</body>
</html>
"""
    body_text = re.sub(r"<[^>]+>", " ", html.split("<body>", 1)[1])
    assert_clean_prose(body_text)
    HTML_OUT.write_text(html, encoding="utf-8")

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--print-to-pdf=" + str(PDF_OUT),
            HTML_OUT.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    info = subprocess.run(["/opt/homebrew/bin/pdfinfo", str(PDF_OUT)], capture_output=True, text=True)
    print(info.stdout)

    preview_dir = ASSETS / "pdf_pages"
    preview_dir.mkdir(exist_ok=True)
    for old in preview_dir.glob("page-*.png"):
        old.unlink()
    subprocess.run(["/opt/homebrew/bin/pdftoppm", "-png", "-r", "125", str(PDF_OUT), str(preview_dir / "page")], check=True)
    print("PDF pages:", sorted(p.name for p in preview_dir.glob("page-*.png")))


# ==================== EDITABLE DOCX BUILDER ====================

def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            tag = f"w:{edge}"
            el = tcBorders.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                tcBorders.append(el)
            for k, v in kwargs[edge].items():
                el.set(qn(f"w:{k}"), str(v))


def add_para_border(p, top=False, bottom=False):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    if top:
        el = OxmlElement("w:top")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "4")
        el.set(qn("w:color"), "222222")
        pBdr.append(el)
    if bottom:
        el = OxmlElement("w:bottom")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "4")
        el.set(qn("w:color"), "222222")
        pBdr.append(el)
    pPr.append(pBdr)


def add_page_number_field(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def set_run_font(run, size=11, bold=False, italic=False, color=None):
    run.font.name = "Times New Roman"
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = color


def shade_cell(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def build_docx() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(21)
    sec.bottom_margin = Mm(19)
    sec.left_margin = Mm(21)
    sec.right_margin = Mm(21)
    sec.header_distance = Mm(10)
    sec.footer_distance = Mm(10)
    sec.different_first_page_header_footer = True

    # Base Normal style
    norm = doc.styles["Normal"]
    norm.font.name = "Times New Roman"
    norm.font.size = Pt(11)
    norm.paragraph_format.line_spacing = 1.4
    norm.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Running Header (pages 2+)
    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_h = hdr.add_run(PROJECT_TITLE)
    set_run_font(r_h, size=9, italic=True, color=RGBColor(0x22, 0x22, 0x22))
    add_para_border(hdr, bottom=True)

    # Running Footer (pages 2+) using borderless 3-col table with top rule
    ftr_p = sec.footer.paragraphs[0]
    ftr_p.paragraph_format.space_before = Pt(0)
    ftr_p.paragraph_format.space_after = Pt(0)
    ftbl = sec.footer.add_table(rows=1, cols=3, width=Mm(168))
    ftbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = [Mm(62), Mm(44), Mm(62)]
    aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT]
    for idx, (w, al) in enumerate(zip(widths, aligns)):
        c = ftbl.rows[0].cells[idx]
        c.width = w
        set_cell_border(
            c,
            top={"val": "single", "sz": 6, "color": "222222"},
            bottom={"val": "none"},
            left={"val": "none"},
            right={"val": "none"},
        )
        p = c.paragraphs[0]
        p.alignment = al
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(0)
        if idx == 0:
            set_run_font(p.add_run("RV College of Engineering"), size=9)
        elif idx == 1:
            set_run_font(p.add_run("2025-26"), size=9)
        else:
            set_run_font(p.add_run("Page No. "), size=9)
            rn = p.add_run()
            set_run_font(rn, size=9)
            add_page_number_field(rn)

    def add_h1(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.2
        set_run_font(p.add_run(text), size=14, bold=True)

    def add_h2(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.2
        set_run_font(p.add_run(text), size=12, bold=True)

    def add_body(text, indent=True, size=11, space_after=6):
        assert_clean_prose(text)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Inches(0.3) if indent else Inches(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.4
        set_run_font(p.add_run(text), size=size)
        return p

    def add_caption(text):
        assert_clean_prose(text)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.2
        set_run_font(p.add_run(text), size=9, italic=True)

    # ===== PAGE 1: COVER =====
    for txt, sz, sb, sa in [
        ("RV College of Engineering", 16, 4, 2),
        ("Experiential Learning", 14.5, 0, 2),
        ("Synopsis", 13.5, 0, 2),
        ("2025-26", 11, 0, 14),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        p.paragraph_format.line_spacing = 1.25
        set_run_font(p.add_run(txt), size=sz, bold=True)

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_after = Pt(16)
    p_img.add_run().add_picture(str(ASSETS / "crest.png"), width=Inches(1.28))

    p_lbl = doc.add_paragraph()
    p_lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lbl.paragraph_format.space_after = Pt(6)
    set_run_font(p_lbl.add_run("Title of the Project"), size=13.5, bold=True)

    p_tit = doc.add_paragraph()
    p_tit.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tit.paragraph_format.space_after = Pt(18)
    p_tit.paragraph_format.line_spacing = 1.3
    set_run_font(
        p_tit.add_run("Physics-Informed Groundwater Modeling and\nSpatial-Temporal Intelligence for Karnataka"),
        size=14.5, bold=True, color=RGBColor(0x8F, 0x00, 0x00),
    )

    for meta in [
        "Theme: Trustworthy AI: Environmental Systems and Scientific Machine Learning",
        "Team No:",
    ]:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pm.paragraph_format.space_after = Pt(4)
        set_run_font(pm.add_run(meta), size=11.5, bold=True)

    p_td = doc.add_paragraph()
    p_td.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_td.paragraph_format.space_before = Pt(10)
    p_td.paragraph_format.space_after = Pt(6)
    set_run_font(p_td.add_run("Team Details"), size=11.5, bold=True)

    t1 = doc.add_table(rows=4, cols=3)
    t1.alignment = WD_TABLE_ALIGNMENT.CENTER
    t1_widths = [Inches(0.9), Inches(1.8), Inches(3.4)]
    t1_rows = [
        ("Sl.No.", "USN", "Name"),
        ("1", "1RV24CS214", "Raghottam Girish Nadgoudar"),
        ("2", "1RV24CS270", "Shriram M Dasappanavar"),
        ("3", "1RV24CS250", "Sandesh M Patrot"),
    ]
    for r_i, row in enumerate(t1_rows):
        for c_i, val in enumerate(row):
            cell = t1.rows[r_i].cells[c_i]
            cell.width = t1_widths[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_border(
                cell,
                top={"val": "single", "sz": 6, "color": "111111"},
                bottom={"val": "single", "sz": 6, "color": "111111"},
                left={"val": "single", "sz": 6, "color": "111111"},
                right={"val": "single", "sz": 6, "color": "111111"},
            )
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            set_run_font(p.add_run(val), size=11, bold=(r_i == 0))

    p_mh = doc.add_paragraph()
    p_mh.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_mh.paragraph_format.space_before = Pt(16)
    p_mh.paragraph_format.space_after = Pt(6)
    set_run_font(p_mh.add_run("Mentor"), size=11.5, bold=True)

    tm = doc.add_table(rows=3, cols=3)
    tm.alignment = WD_TABLE_ALIGNMENT.CENTER
    tm_widths = [Inches(1.4), Inches(3.4), Inches(1.3)]
    tm_rows = [
        ("Name:", "Dr. Chethana R Murthy", ""),
        ("Designation:", "Associate Professor", ""),
        ("Department:", "Computer Science and Engineering", "Signature"),
    ]
    for r_i, row in enumerate(tm_rows):
        for c_i, val in enumerate(row):
            cell = tm.rows[r_i].cells[c_i]
            cell.width = tm_widths[c_i]
            set_cell_border(cell, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i == 2 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            set_run_font(p.add_run(val), size=11, bold=True)

    doc.add_page_break()

    # ===== PAGE 2: 1. INTRODUCTION =====
    add_h1("1. Introduction")
    for p in INTRO_PARAS:
        add_body(p)
    doc.add_page_break()

    # ===== PAGE 3: 2. PROBLEM DEFINITION =====
    add_h1("2. Problem Definition")
    add_h2("2.1 Problem Statement")
    for p in PROB_21_PARAS:
        add_body(p)
    add_h2("2.2 Background and Literature Review")
    for p in PROB_22_PARAS:
        add_body(p)
    doc.add_page_break()

    # ===== PAGE 4: 3. OBJECTIVES =====
    add_h1("3. Objectives")
    add_body("The work tracks six concrete engineering and research goals. Each objective maps to a runnable script, an automated check in tests/, or a section of the delivered dashboard.")
    for idx, (lead, body_txt) in enumerate(OBJECTIVES, 1):
        assert_clean_prose(lead + body_txt)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.2)
        p.paragraph_format.space_after = Pt(5.5)
        p.paragraph_format.line_spacing = 1.4
        set_run_font(p.add_run(f"{idx}. {lead}"), size=11, bold=True)
        set_run_font(p.add_run(body_txt), size=11)
    add_body(OBJECTIVE_OUTRO)
    doc.add_page_break()

    # ===== PAGES 5-7: 4. METHODOLOGY =====
    add_h1("4. Methodology")
    add_h2("4.1 Data Architecture and Audit Corrections")
    add_body("The primary panel contains 39,052 quarterly observations across 1,542 CGWB stations (January 2013 to April 2022), alongside 6 valid GRACE mascons, a 0.05-degree DEM (dem_karnataka_005deg.nc), 5.64 million raw NWIC six-hourly telemetry readings (2018 to 2026), NASA POWER 0.5-degree daily meteorology, 282,206 district-day gauge rainfall records, and 42 CGWB principal aquifer polygons.")
    add_body("An early audit exposed five critical bugs in the initial R5a DeepONet-PINN pipeline: (1) training on absolute head_m caused the network to spend capacity learning elevation topography rather than aquifer dynamics; (2) clamping PDE loss at 0.5 killed physics gradients, leaving true normalized PDE residual RMSE at 1,441.6; (3) summing derivatives directly over normalized lat_n and lon_n introduced a 2.28x spatial anisotropy distortion; (4) feeding a static GRACE matrix collapsed the branch encoder to a constant vector; and (5) learned per-station bias embeddings remained stuck at zero on unseen test stations. Figure 4.1 shows the revised R6 and multi-track pipeline designed to eliminate every one of these flaws.")

    pf = doc.add_paragraph()
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.paragraph_format.space_before = Pt(4)
    pf.paragraph_format.space_after = Pt(2)
    pf.add_run().add_picture(str(ASSETS / "fig4_pipeline.png"), width=Inches(5.6))
    add_caption("Fig. 4.1: End-to-end physics-informed modeling, multi-track evaluation, and visualization pipeline.")
    doc.add_page_break()

    add_h1("4. Methodology (continued)")
    add_h2("4.2 PirateNet-PINN Formulation (R6)")
    add_body("The R6 model (src/models/pirate_pinn.py) predicts groundwater anomaly dh(x, y, t) in normalized units using training-split statistics only. Spatial coordinates are converted into physical kilometres scaled by 400 km, accounting for latitude curvature via cos(lat) so second derivatives reflect true isotropic distances. Rather than encoding a fixed vector from all 85 GRACE months, the network interpolates GRACE anomalies locally across four lagged windows (0, 45, 90, and 180 days) together with annual seasonal harmonics and three DEM descriptors (normalized elevation, local slope, and terrain relief).")
    add_body("A subtle failure mode discovered during verification was derivative kinks: bilinear DEM sampling and piecewise-linear time interpolation produced discontinuous second derivatives during PDE checks. Replacing both with C2-smooth quintic smoothstep interpolation eliminated all second-order discontinuities.")
    add_body("The backbone maps multi-scale random Fourier features (spatial bandwidths 1.0, 3.0, and 8.0, plus low-frequency space-time features) through three PirateBlock layers of width 128 using SiLU activations and two gating projections U and V. Each block blends its nonlinear output with its identity shortcut via a trainable scalar alpha initialized to zero, letting the network begin shallow and deepen smoothly. During training, spatial coordinates are perturbed by 30 km Gaussian jitter (chosen via validation over 10 to 100 km) because unregularized coordinate networks memorize training stations within 50 iterations.")
    add_body("Physics regularization enforces the metric-scaled 2D linearized Boussinesq equation in physical units:")

    peq = doc.add_paragraph()
    peq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    peq.paragraph_format.space_after = Pt(5)
    set_run_font(
        peq.add_run("r(x, y, t) = [ Sy(x,y) (dh/dt) - T(x,y) (d2h/dX2 + d2h/dY2) - (R(x,y,t) - P(x,y,t) + E(x,y,t)) ] / F0"),
        size=10.5, italic=True,
    )
    add_body("where F0 = 0.1 mm/day fixes a physical flux scale, Sy in [0.005, 0.05], and T in [5, 500] m2/day. Recharge R follows a von Mises monsoon pulse modulated by regional GRACE, while pumping P follows an orthogonal dry-season pulse, removing the exact additive nullspace between recharge and pumping. A bounded discrepancy term E(x,y,t) captures non-seasonal residuals and is penalized in the loss so physical fluxes cannot collapse. PDE residuals are never clamped; exponential moving averages of gradient norms balance data loss against PDE loss dynamically. When enabled, GRACE mass conservation enters as a soft Huber constraint matching mascon-mean Sy * dh against observed GWS anomaly divided by a learned amplification factor eta.", indent=False)

    add_h2("4.3 Multi-Track Benchmarks and Telemetry QA")
    add_body("To test whether physics helps or if spatial features dominate, we unified all comparators under a strict single scorer (src/training/protocol_eval.py). In Track A (fully ungauged), 5-seed PirateNet-PINN (both PDE-only and PDE+GRACE) is compared against stored LSTM and XGBoost baselines as well as re-tuned HistGBDT, CatBoost, LightGBM, and validation-weighted blends on 13 GRACE and coordinate features. We also ran a 180-configuration regularization scan, response-function transfer, spatial kriging of coefficients, and synthetic PINN pretraining across 20 simulated networks.")
    doc.add_page_break()

    add_h1("4. Methodology (continued)")
    add_body("For Track B (semi-gauged), we computed inverse-distance weighted (IDW) neighbor fields at radii of 2, 5, 10, and 20 km under both strict train-only neighbors and an in-region monitoring assumption. For Track C (gauged forecasting), we trained AR(3) autoregressive models coupled with GRACE and NASA POWER meteorology across 1 to 12 month horizons on cleaned time series.")
    add_body("External NWIC telemetry (5,635,222 raw six-hourly rows across 2,072 station codes from 2018 to 2026) required strict quality control in src/data/telemetry.py. Before cleaning, 8.8% of month-to-month jumps exceeded 5 m, 4.7% of rows were duplicated, and 2026 exports switched date formats while truncating at 1,000,000 rows. Function clean_monthly3 filters months with fewer than 60 readings, drops single-month spikes, splits series rather than bridging across datum jumps larger than 8 m, and keeps segments of at least 18 months, yielding 786 clean segments (27,927 station-months) for empirical ceiling and forecast testing.")
    add_h2("4.4 Automated Validation Suite and Intelligence Console")
    add_body("A standalone pytest suite under tests/ verifies the pipeline without trusting project training code. Suite test_01 confirms zero station overlap and a 16.3 km median test-to-train distance. Suite A compares PyTorch autograd against finite differences; Suite B validates PDE residuals using independent Richardson finite differences across finite-volume regimes; Suite C checks SHA-256 dataset hashes and baseline reproduction; Suite D runs 10 synthetic twin noise-sweep scenarios plus SVD identifiability; and Suite H checks 5-seed determinism and statistical confidence via 1,000 paired station-level bootstrap resamples.")
    add_body("The analytical frontend and API live in dashboard/. A FastAPI server (dashboard/backend/app.py) loads the engineered feature panel (39,052 rows by 59 columns), simplified Karnataka and 42 CGWB aquifer GeoJSON boundaries, and 282,206 rows of precomputed district daily rainfall, exposing 15 REST endpoints alongside the built React 18 and TypeScript single-page application. MapLibre GL renders 2D geospatial stations, React Three Fiber renders an optional 3D depth field, and ECharts powers all analytical plots across eight views (Overview, Spatial, Temporal, Hydrogeology, Rainfall, Models, Forecast, and Risk) plus a plain-language Guide page. A separate lightweight training monitor (src/dashboard/server.py) reads live process heartbeats to display active progress and ETA during training runs.")
    doc.add_page_break()

    # ===== PAGES 8-9: 5. RESULTS AND DISCUSSION =====
    add_h1("5. Results and Discussion")
    add_body("Every simulation score below is measured strictly on the 251 spatially held-out CGWB test stations (6,351 rows) using groundwater anomaly dh_m as target. Results for Track C use observed target-well histories and are never mixed into Tracks A or B.", size=10, space_after=4)

    def add_styled_table(headers, rows, col_widths, bold_rows=()):
        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for c_i, h in enumerate(headers):
            c = tbl.rows[0].cells[c_i]
            c.width = col_widths[c_i]
            shade_cell(c, "F2F4F7")
            set_cell_border(c, top={"val": "single", "sz": 6, "color": "222222"}, bottom={"val": "single", "sz": 6, "color": "222222"}, left={"val": "single", "sz": 6, "color": "222222"}, right={"val": "single", "sz": 6, "color": "222222"})
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            set_run_font(p.add_run(h), size=8.5, bold=True)
        for r_i, row in enumerate(rows):
            is_bold = r_i in bold_rows
            for c_i, val in enumerate(row):
                c = tbl.rows[r_i + 1].cells[c_i]
                c.width = col_widths[c_i]
                set_cell_border(c, top={"val": "single", "sz": 4, "color": "222222"}, bottom={"val": "single", "sz": 4, "color": "222222"}, left={"val": "single", "sz": 4, "color": "222222"}, right={"val": "single", "sz": 4, "color": "222222"})
                p = c.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (2 <= c_i <= 4 and len(headers) == 6) or (c_i == 1 and len(headers) == 3) else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(1.8)
                p.paragraph_format.space_after = Pt(1.8)
                p.paragraph_format.line_spacing = 1.15
                set_run_font(p.add_run(val), size=8.2, bold=(is_bold and c_i in (1, 2, 3, 4)))

    t51_headers = ["Track", "Model / Configuration", "Pooled NSE", "Per-Well Med.", "RMSE (m)", "Notes / Physics Gate"]
    t51_widths = [Inches(0.85), Inches(1.55), Inches(0.85), Inches(0.85), Inches(0.8), Inches(1.65)]
    t51_rows = [
        ("A (ungauged)", "Climatology Regional / XGBoost (sim)", "0.082 / 0.148", "0.037 / 0.168", "2.470 / 2.380", "Stored baselines"),
        ("A (ungauged)", "LSTM (stored baseline)", "0.1853", "0.1945", "2.3276", "Previous deep-learning best"),
        ("A (ungauged)", "R6 PirateNet-PINN (PDE + GRACE, 5 seeds)", "0.196 +/- 0.005", "0.243 +/- 0.014", "2.312 +/- 0.007", "PDE RMSE 0.709 (< 1.0 PASS)"),
        ("A (ungauged)", "R6 PirateNet-PINN (PDE-only, 5 seeds)", "0.207 +/- 0.004", "0.258 +/- 0.015", "2.297 +/- 0.006", "Beats LSTM (+0.025 pooled CI excl. 0)"),
        ("A (ungauged)", "HistGBDT / CatBoost (5-seed base)", "0.2252 / 0.2259", "0.274 / 0.257", "2.270 / 2.269", "13 GRACE + static features"),
        ("A (ungauged)", "Ensemble: HistGBDT + CatBoost", "0.2302", "0.2630", "2.2625", "KGE 0.188; +0.0049 vs HistGBDT (P=0.93)"),
        ("B (semi-gauged)", "Blend: HistGBDT + CatBoost + nb20", "0.2469", "0.2789", "2.2378", "KGE 0.247; +0.0222 CI [+0.013,+0.033]"),
        ("C (forecast)", "AR3 + GRACE + met (1m / 2m / 3m)", "0.608 / 0.359 / 0.112", "0.513 / 0.265 / -0.04", "1.833 / 2.340 / -", "Gauged NWIC series (2022 to 2026)"),
    ]
    add_styled_table(t51_headers, t51_rows, t51_widths, bold_rows=(3, 5, 6))
    add_caption("Table 5.1: Canonical test-split metrics across Tracks A, B, and C (target: dh_m). Tracks use different inputs and are separated.")

    t52_headers = ["Diagnostic / Ablation Experiment", "Measured Result", "Physical / Statistical Verdict"]
    t52_widths = [Inches(2.1), Inches(2.2), Inches(2.25)]
    t52_rows = [
        ("R6 Gate Run (20261201-013717_r6_final_s2)", "PDE RMSE 0.69; Sy 0.0076 to 0.0217; monsoon/dry 6.85", "54 passed, 2 skipped, 0 failed in full pytest gate"),
        ("R6 GRACE Coupling (water depth)", "Storage corr 0.62; amplification eta = 3.76", "Soft Huber passes; hard GRACE loss drops val NSE to 0.10"),
        ("Shared Protocol Exp 1 to 3 (blend / synth / mascon)", "Blend 0.228; synth 0.205; mascon w=0.8 drops to 0.180", "No gain outside bootstrap noise; mascon loss hurts skill"),
        ("Feature Ablations (POWER met, gauge rain, geology)", "+met 0.217; +rain 0.181; +static 0.217 vs base 0.225", "Extra covariates overfit train stations and lower test NSE"),
        ("NWIC Telemetry Transfer & Colocated Ceiling", "24% covered (<5 km); ceiling 0.220; CGWB r = 0.331", "Transfer NSE 0.175 vs 0.177 base; empirical limit ~0.33"),
    ]
    add_styled_table(t52_headers, t52_rows, t52_widths)
    add_caption("Table 5.2: Independent physics validation, ablation tests, and empirical data-ceiling diagnostics.")

    # Side-by-side Fig 5.1 and 5.2 in borderless 2-col table
    fig_tbl = doc.add_table(rows=2, cols=2)
    fig_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    fig_imgs = [ASSETS / "fig_nse_comparison.png", FIG_CONV]
    fig_caps = [
        "Fig. 5.1: Model pooled and per-well median NSE against the empirical colocated-well ceiling (r = 0.33).",
        "Fig. 5.2: R6 PirateNet-PINN training trajectory showing unclamped PDE convergence and validation NSE ~0.30.",
    ]
    for idx in range(2):
        c0 = fig_tbl.rows[0].cells[idx]
        c1 = fig_tbl.rows[1].cells[idx]
        c0.width = Inches(3.25)
        c1.width = Inches(3.25)
        set_cell_border(c0, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
        set_cell_border(c1, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.add_run().add_picture(str(fig_imgs[idx]), width=Inches(3.15))
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.line_spacing = 1.15
        set_run_font(p1.add_run(fig_caps[idx]), size=8.5, italic=True)
    doc.add_page_break()

    add_h1("5. Results and Discussion (continued)")
    add_body("Three clear lessons emerge from Table 5.1 and Table 5.2. First, fixing the R5a target bug and coordinate scaling allows the R6 PirateNet-PINN to beat the stored LSTM baseline reliably: on 5-seed paired station bootstraps, R6 PDE-only improves pooled NSE by +0.025 (95% CI [+0.008, +0.042]) and per-well median NSE by +0.068 ([+0.029, +0.108]) while satisfying the normalized Boussinesq PDE threshold (0.69 < 1.0) and producing a physically realistic 6.85x monsoon-to-dry recharge ratio.")
    add_body("Second, tree ensembles (HistGBDT + CatBoost reaching 0.2302) sit slightly above the PINN (0.207) on pooled NSE because axis-aligned splits fit local spatial clusters without coordinate smoothing, yet both models converge near the true information limit. Variance decomposition proves 98.9% of anomaly variance is temporal, while two CGWB wells at the same location correlate at only r = 0.331. Furthermore, adding 5.64 million NWIC telemetry records or daily district rainfall degrades or fails to beat the base feature set because unmonitored test wells lie a median 18.1 km away and exhibit site-specific pumping amplitudes. Significant gains arrive only when in-region same-month neighbors are available (Track B: 0.2469, P = 1.00) or when forecasting with a station's own history (Track C: 0.608 at 1 month, decaying by month 3).", space_after=6)

    # 2x2 screenshots grid
    ss_tbl = doc.add_table(rows=4, cols=2)
    ss_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    ss_items = [
        (ASSETS / "ss_overview.jpg", Inches(2.05), "Fig. 5.3: Executive overview view displaying statewide well counts, anomaly trends, and rainfall coupling."),
        (ASSETS / "ss_models.jpg", Inches(2.45), "Fig. 5.4: Model intelligence centre enforcing strict separation across Tracks A, B, and C on 251 test wells."),
        (ASSETS / "ss_forecast.jpg", Inches(2.95), "Fig. 5.5: Track C short-term forecasting studio illustrating rapid skill decay beyond 2-month leads."),
        (ASSETS / "ss_risk.jpg", Inches(2.75), "Fig. 5.6: Composite district risk view combining decline trend, mean depth, and monitoring gap."),
    ]
    for idx, (img_p, img_w, cap) in enumerate(ss_items):
        r_img = (idx // 2) * 2
        r_cap = r_img + 1
        col = idx % 2
        ci = ss_tbl.rows[r_img].cells[col]
        cc = ss_tbl.rows[r_cap].cells[col]
        ci.width = Inches(3.25)
        cc.width = Inches(3.25)
        set_cell_border(ci, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
        set_cell_border(cc, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
        pi = ci.paragraphs[0]
        pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pi.paragraph_format.space_before = Pt(3)
        pi.paragraph_format.space_after = Pt(2)
        pi.add_run().add_picture(str(img_p), width=img_w)
        pc = cc.paragraphs[0]
        pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(1)
        pc.paragraph_format.space_after = Pt(5)
        pc.paragraph_format.line_spacing = 1.15
        set_run_font(pc.add_run(cap), size=8.5, italic=True)
    doc.add_page_break()

    # ===== PAGE 10: 6. EXPECTED OUTCOMES =====
    add_h1("6. Expected Outcomes")
    add_body("The repository delivers reproducible research code, audited benchmark artifacts, and a live intelligence application rather than a slide-only prototype. Every number stated in Section 5 can be regenerated from the checked-in scripts and data files.")
    outcomes = [
        ("A physically sound PINN baseline (R6).", " Switching from topography-dominated absolute head to anomaly dh_m with C2 interpolation and unclamped gradient-balanced residuals yields 54 passing validation tests, physically plausible specific yield (0.0076 to 0.0217), and statistically significant improvement over the prior LSTM baseline."),
        ("An honest ceiling benchmark across three separate tracks.", " By proving the colocated-well ceiling (r = 0.331) and evaluating 200+ tabular, kriging, synthetic-pretraining, and NWIC telemetry configurations, the project establishes defensible reference marks: Track A at 0.230 pooled NSE, Track B at 0.247 with regional network context, and Track C at 0.608 for 1-month gauged forecasts."),
        ("Cleaned national telemetry and climate pipelines.", " Function clean_monthly3 turns 5.64 million noisy NWIC readings into 786 verified station-segments (27,927 station-months) free of logger datum-jump artefacts, paired with precomputed district daily rainfall and CGWB aquifer overlays."),
        ("An interactive, guardrail-enforced intelligence console.", " The FastAPI and React/TypeScript application serves eight analytical modules and an interactive Guide at http://127.0.0.1:8010/, keeping quarterly observations distinct from daily rain and warning users against cross-track comparisons or treating the composite risk score as an official government classification."),
        ("Clear guidance for future field impact.", " Because unmonitored prediction hits a sub-kilometre pumping noise floor, further ungauged hyperparameter search will not move Karnataka NSE to 0.45. Meaningful operational progress requires instrumenting currently unmonitored target wells (enabling Track B/C updates) and integrating finer local pumping or lithology records where available."),
    ]
    for lead, rest in outcomes:
        assert_clean_prose(lead + rest)
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.4
        set_run_font(p.add_run(lead), size=11, bold=True)
        set_run_font(p.add_run(rest), size=11)
    doc.add_page_break()

    # ===== PAGE 11: 7. REFERENCES (APA 7th, justified, Times New Roman) =====
    add_h1("7. References")
    for pre, ital, post in APA_REFERENCES:
        assert_clean_prose(pre + ital + post)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6.5)
        p.paragraph_format.line_spacing = 1.4
        set_run_font(p.add_run(pre), size=10.8)
        set_run_font(p.add_run(ital), size=10.8, italic=True)
        set_run_font(p.add_run(post), size=10.8)

    doc.add_page_break()

    # ===== PAGE 12: REPOSITORY QR =====
    p_qr_title = doc.add_paragraph()
    p_qr_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_qr_title.paragraph_format.space_before = Pt(88)
    p_qr_title.paragraph_format.space_after = Pt(18)
    set_run_font(p_qr_title.add_run("Scan to open the repository"), size=15, bold=True)

    p_qr_img = doc.add_paragraph()
    p_qr_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_qr_img.paragraph_format.space_after = Pt(14)
    p_qr_img.add_run().add_picture(str(ASSETS / "repo_qr.png"), width=Inches(2.35))

    p_qr_url = doc.add_paragraph()
    p_qr_url.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_qr_url.paragraph_format.space_after = Pt(16)
    set_run_font(p_qr_url.add_run("https://github.com/Shriram-M-D/Physics-Informed-Neural-Network"), size=10.5)

    p_qr_note = doc.add_paragraph()
    p_qr_note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_qr_note.paragraph_format.left_indent = Inches(0.35)
    p_qr_note.paragraph_format.right_indent = Inches(0.35)
    p_qr_note.paragraph_format.first_line_indent = Inches(0)
    p_qr_note.paragraph_format.line_spacing = 1.4
    set_run_font(
        p_qr_note.add_run(
            "Code, training scripts, evaluation results, and this synopsis are kept in the same repository. "
            "The PirateNet-PINN modules, tabular benchmarks, and analytical dashboard packages live in "
            "separate folders inside it so each component can run on its own."
        ),
        size=11,
    )

    doc.save(str(DOCX_OUT))
    print(f"Wrote editable DOCX: {DOCX_OUT}")


if __name__ == "__main__":
    build_html_and_pdf()
    build_docx()
