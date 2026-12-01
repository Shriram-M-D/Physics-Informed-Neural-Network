#!/usr/bin/env python3
"""Builds frontend/index.html (single static page, no external requests).

Numbers come from, in this order:
  reports/*.json, reports/junit.xml          (read at build time)
  frontend/data/learning_curve.csv           (output of analysis/04_learning_curve.py)
  ANALYSIS dict below                        (printed output of analysis/01..06, copied by hand)
Nothing under backend/ is read or written. Run:  python3 frontend/build.py
"""
import json, csv, html, re
from pathlib import Path
from collections import defaultdict
import statistics as st

ROOT = Path(__file__).resolve().parent.parent
FE = Path(__file__).resolve().parent
R = ROOT / "reports"
J = lambda n: json.loads((R / n).read_text())

ms = J("r6_multiseed.json")
po = J("r6_pdeonly_multiseed.json")
fc = J("r6_forecast.json")
ph = J("physics_metrics.json")["metrics"]
tr = J("test_results.json")["summary"]["test_summary"]
junit = (R / "junit.xml").read_text()
jt = {k: int(re.search(f'{k}="(\\d+)"', junit).group(1)) for k in ("tests", "failures", "errors", "skipped")}
jt["passed"] = jt["tests"] - jt["failures"] - jt["errors"] - jt["skipped"]
bl = ms["baselines_recomputed_from_predictions_wells_csv"]
p1 = J("protocol_exp1_blend.json"); p2 = J("protocol_exp2_synth.json"); p3 = J("protocol_exp3_gwells.json")
pm_members = J("protocol_members.json"); aggj = J("aggregate_scores.json")
CT = ROOT / "climate_test"
cl_a = json.loads((CT / "results.json").read_text()); cl_b = json.loads((CT / "results_neighbors.json").read_text())
cl_blend = json.loads((CT / "blend_results.json").read_text())
ss1, ss2, ss3 = p1["seed_summary"], p2["seed_summary"], p3["seed_summary"]
jtime = float(re.search(r'time="([\d.]+)"', junit).group(1))
phys_run = J("physics_metrics.json")["run"]

# ---- numbers measured in this project's data-limits analysis (scripts in frontend/analysis) ----
A = dict(
    rows=39052, stations=1542, months_with_data=37, months_total=112,
    cal_rows={"Jan": 10791, "Feb": 0, "Mar": 4, "Apr": 543, "May": 7762, "Jun": 0, "Jul": 0, "Aug": 9355,
              "Sep": 0, "Oct": 1, "Nov": 10595, "Dec": 1},
    deterministic=[  # label, pooled NSE, median per-well NSE   (analysis/06)
        ("Zero anomaly", -0.001, -0.004),
        ("Statewide calendar-month climatology", 0.084, 0.041),
        ("GRACE storage x one fitted scale (water balance)", 0.141, 0.112),
        ("GRACE storage x scale per mascon", 0.147, 0.108),
        ("Basin same-month mean of training wells", 0.168, 0.125),
        ("Gradient boosting (lat, lon, elevation, time, GRACE)", 0.201, 0.238),
        ("Ceiling: each test well's own seasonal cycle (uses test labels)", 0.298, 0.346),
    ],
)

# ------------------------------------------------------------------ svg helpers
def esc(s): return html.escape(str(s))

def hbar(rows, vmin, vmax, w=640, rowh=26, left=250, right=70, fmt="{:.3f}", note_zero=True):
    """rows: dict(label, v, err=None, kind='base'|'ours'|'muted')"""
    h = rowh * len(rows) + 30
    pw = w - left - right
    x = lambda v: left + (v - vmin) / (vmax - vmin) * pw
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart">']
    import math
    stp = 0.05 if (vmax - vmin) <= 0.4 else 0.1
    for t in [round(k * stp, 2) for k in range(math.ceil(vmin / stp - 1e-9), math.floor(vmax / stp + 1e-9) + 1)]:
        o.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="0" y2="{h-22}" class="grid"/>')
        o.append(f'<text x="{x(t):.1f}" y="{h-6}" class="tick" text-anchor="middle">{t:.2f}</text>')
    if vmin < 0 < vmax:
        o.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="{h-22}" class="zero"/>')
    for i, r in enumerate(rows):
        y = i * rowh + 4
        v = r["v"]
        x0, x1 = sorted((x(0) if vmin < 0 else x(vmin), x(v)))
        o.append(f'<text x="{left-10}" y="{y+rowh/2+1:.1f}" class="lab" text-anchor="end">{esc(r["label"])}</text>')
        o.append(f'<rect x="{x0:.1f}" y="{y+4}" width="{max(x1-x0,1):.1f}" height="{rowh-12}" class="bar {r.get("kind","base")}"/>')
        if r.get("err"):
            e = r["err"]
            o.append(f'<line x1="{x(v-e):.1f}" x2="{x(v+e):.1f}" y1="{y+rowh/2-1:.1f}" y2="{y+rowh/2-1:.1f}" class="err"/>')
            for xx in (x(v - e), x(v + e)):
                o.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{y+7}" y2="{y+rowh-9}" class="err"/>')
        tx = x(max(v, 0) + (r.get("err") or 0)) + 6 if v >= 0 else x(v) - 6
        anchor = "start" if v >= 0 else "end"
        o.append(f'<text x="{tx:.1f}" y="{y+rowh/2+1:.1f}" class="val" text-anchor="{anchor}">{fmt.format(v)}</text>')
    o.append("</svg>")
    return "".join(o)

def linechart(series, w=640, h=300, xlabel="", ylabel="", ymin=-0.3, ymax=0.3):
    L, Rr, T, B = 56, 120, 14, 44
    xs = sorted({p[0] for s in series for p in s["pts"]})
    x = lambda v: L + (v - 0) / (1100 - 0) * (w - L - Rr)
    y = lambda v: T + (ymax - v) / (ymax - ymin) * (h - T - B)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart">']
    for t in [round(k * 0.1, 2) for k in range(round(ymin * 10), round(ymax * 10) + 1)]:
        o.append(f'<line x1="{L}" x2="{w-Rr}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="{"zero" if abs(t)<1e-9 else "grid"}"/>')
        o.append(f'<text x="{L-8}" y="{y(t)+4:.1f}" class="tick" text-anchor="end">{t:.2f}</text>')
    for t in (0, 250, 500, 750, 1000):
        o.append(f'<text x="{x(t):.1f}" y="{h-24}" class="tick" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{(L+w-Rr)/2:.1f}" y="{h-5}" class="axis" text-anchor="middle">{esc(xlabel)}</text>')
    for s in series:
        pts = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b, _ in s["pts"])
        o.append(f'<polyline points="{pts}" class="line {s["cls"]}"/>')
        for a, b, sd in s["pts"]:
            if sd:
                o.append(f'<line x1="{x(a):.1f}" x2="{x(a):.1f}" y1="{y(max(b-sd,ymin)):.1f}" y2="{y(min(b+sd,ymax)):.1f}" class="whisk {s["cls"]}"/>')
            o.append(f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="3" class="dot {s["cls"]}"/>')
        a, b, _ = s["pts"][-1]
        o.append(f'<text x="{x(a)+8:.1f}" y="{y(b)+4:.1f}" class="lab {s["cls"]}t">{esc(s["name"])}</text>')
    o.append("</svg>")
    return "".join(o)

def colbar(items, w=640, h=210, vmax=12000):
    L, B, T = 46, 30, 12
    n = len(items); bw = (w - L - 10) / n
    y = lambda v: T + (1 - v / vmax) * (h - T - B)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" class="chart">']
    for t in (0, 4000, 8000, 12000):
        o.append(f'<line x1="{L}" x2="{w-10}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>')
        o.append(f'<text x="{L-6}" y="{y(t)+4:.1f}" class="tick" text-anchor="end">{t:,}</text>')
    for i, (k, v) in enumerate(items):
        xx = L + i * bw
        o.append(f'<rect x="{xx+6:.1f}" y="{y(v):.1f}" width="{bw-12:.1f}" height="{h-B-y(v):.1f}" class="bar {"ours" if v>500 else "muted"}"/>')
        o.append(f'<text x="{xx+bw/2:.1f}" y="{h-12}" class="tick" text-anchor="middle">{k}</text>')
        if v:
            o.append(f'<text x="{xx+bw/2:.1f}" y="{y(v)-4:.1f}" class="val" text-anchor="middle">{v:,}</text>')
    o.append("</svg>")
    return "".join(o)

def table(head, rows, cls="", num_from=1):
    o = [f'<table class="{cls}"><thead><tr>']
    for i, h in enumerate(head):
        o.append(f'<th{" class=n" if i>=num_from else ""}>{h}</th>')
    o.append("</tr></thead><tbody>")
    for r in rows:
        strong = isinstance(r, tuple) and r and r[0] == "!"
        cells = r[1:] if strong else r
        o.append("<tr" + (' class="em"' if strong else "") + ">")
        for i, c in enumerate(cells):
            o.append(f'<td{" class=n" if i>=num_from else ""}>{c}</td>')
        o.append("</tr>")
    o.append("</tbody></table>")
    return "".join(o)

f3 = lambda v: f"{v:.3f}"
pm = lambda d, k: f'{d["per_seed_summary"][k]["mean"]:.3f} &plusmn; {d["per_seed_summary"][k]["std"]:.3f}'

# ------------------------------------------------------------------ learning curve (from csv)
lc = defaultdict(lambda: defaultdict(list))
nst = {}
for row in csv.DictReader(open(FE / "data" / "learning_curve.csv")):
    f = float(row["frac"]); lc[row["model"]][f].append(float(row["nse_pooled"])); nst[f] = int(row["n_st"])
def ser(model, name, cls):
    pts = []
    for f in sorted(lc[model]):
        v = lc[model][f]; pts.append((nst[f], st.mean(v), st.pstdev(v) if len(v) > 1 else 0))
    return dict(name=name, cls=cls, pts=pts)
lc_chart = linechart([ser("GBM lat/lon/elev/time/GRACE", "Boosted trees", "c1"),
                      ser("Ridge month-effect", "Month effect only", "c2"),
                      ser("IDW same-month k=8", "Nearest wells", "c3")],
                     xlabel="Training stations used (of 1,034). Whiskers: one standard deviation over 5 random subsets",
                     ymin=-0.4, ymax=0.3)
lc_rows = []
for f in sorted(lc["GBM lat/lon/elev/time/GRACE"]):
    g = st.mean(lc["GBM lat/lon/elev/time/GRACE"][f]); r_ = st.mean(lc["Ridge month-effect"][f]); i_ = st.mean(lc["IDW same-month k=8"][f])
    lc_rows.append((f"{nst[f]:,}", f3(g), f3(r_), f3(i_)))

# ------------------------------------------------------------------ charts
sim_rows = [
    dict(label="Regional climatology", v=bl["climatology_regional"]["pooled_nse"], kind="muted"),
    dict(label="XGBoost", v=bl["xgboost_sim"]["pooled_nse"], kind="base"),
    dict(label="LSTM", v=bl["lstm"]["pooled_nse"], kind="base"),
    dict(label="R6 with soft GRACE term (5 seeds)", v=ms["per_seed_summary"]["pooled_nse"]["mean"], err=ms["per_seed_summary"]["pooled_nse"]["std"], kind="ours"),
    dict(label="R6 PDE only (5 seeds)", v=po["per_seed_summary"]["pooled_nse"]["mean"], err=po["per_seed_summary"]["pooled_nse"]["std"], kind="ours"),
    dict(label="Tree ensemble (5 seeds)", v=ss1["trees"]["pooled_nse"]["mean"], err=ss1["trees"]["pooled_nse"]["std"], kind="base"),
    dict(label="Average blend of 4 (5 seeds)", v=ss1["blend_avg"]["pooled_nse"]["mean"], err=ss1["blend_avg"]["pooled_nse"]["std"], kind="ours"),
]
sim_med = [
    dict(label="Regional climatology", v=bl["climatology_regional"]["nse_median"], kind="muted"),
    dict(label="XGBoost", v=bl["xgboost_sim"]["nse_median"], kind="base"),
    dict(label="LSTM", v=bl["lstm"]["nse_median"], kind="base"),
    dict(label="R6 with soft GRACE term (5 seeds)", v=ms["per_seed_summary"]["nse_median"]["mean"], err=ms["per_seed_summary"]["nse_median"]["std"], kind="ours"),
    dict(label="R6 PDE only (5 seeds)", v=po["per_seed_summary"]["nse_median"]["mean"], err=po["per_seed_summary"]["nse_median"]["std"], kind="ours"),
    dict(label="Tree ensemble (5 seeds)", v=ss1["trees"]["per_well_median_nse"]["mean"], err=ss1["trees"]["per_well_median_nse"]["std"], kind="base"),
    dict(label="Average blend of 4 (5 seeds)", v=ss1["blend_avg"]["per_well_median_nse"]["mean"], err=ss1["blend_avg"]["per_well_median_nse"]["std"], kind="ours"),
]
b = fc["baselines_same_protocol"]
fc_rows = [
    dict(label="Climatology", v=b["climatology"]["nse_pooled"], kind="muted"),
    dict(label="Persistence", v=b["persistence"]["nse_pooled"], kind="muted"),
    dict(label="R6 field alone (3 seeds)", v=fc["summary"]["field_causal"]["nse_pooled"]["mean"], err=fc["summary"]["field_causal"]["nse_pooled"]["std"], kind="ours"),
    dict(label="R6 plus station memory (3 seeds)", v=fc["summary"]["assim_causal"]["nse_pooled"]["mean"], err=fc["summary"]["assim_causal"]["nse_pooled"]["std"], kind="ours"),
    dict(label="XGBoost", v=b["xgboost"]["nse_pooled"], kind="base"),
]
det_rows = [dict(label=l, v=p, kind=("ours" if "Gradient" in l else "muted" if "Ceiling" in l else "base")) for l, p, _ in A["deterministic"]]

bs1 = ms["paired_bootstrap_ensemble_minus_lstm"]; bs2 = po["paired_bootstrap_ensemble_minus_lstm"]
bx1 = ms["paired_bootstrap_ensemble_minus_xgboost_sim"]; bx2 = po["paired_bootstrap_ensemble_minus_xgboost_sim"]
ci = lambda d: f'{d["diff_mean"]:+.3f} [{d["ci95"][0]:+.3f}, {d["ci95"][1]:+.3f}]'
def verdict(d): return "excludes 0" if (d["ci95"][0] > 0 or d["ci95"][1] < 0) else "includes 0"

fcs = fc["summary"]
q = tr["station_nse_quantiles"]

# ------------------------------------------------------------------ page
CSS = """
:root{--bg:#fbfaf7;--ink:#1d1d1b;--mute:#66665f;--rule:#d9d6cc;--soft:#f1efe8;--a:#2b4a63;--b:#9a4b2b;--c:#8a8a82}
@media (prefers-color-scheme:dark){:root{--bg:#171715;--ink:#e9e7df;--mute:#a09e94;--rule:#3a3935;--soft:#22221f;--a:#8fb3d1;--b:#d99272;--c:#7d7b72}}
*{box-sizing:border-box}
html{font-size:17px;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Charter,'Iowan Old Style','Palatino Linotype',Georgia,serif;line-height:1.6}
a{color:var(--a)}
.wrap{max-width:62rem;margin:0 auto;padding:0 1.25rem}
header{border-bottom:1px solid var(--rule);padding:3rem 0 1.6rem}
header h1{font-size:2rem;line-height:1.2;margin:0 0 .5rem;font-weight:600;letter-spacing:-.01em}
header p{margin:.2rem 0;color:var(--mute);font-size:.95rem}
.layout{display:grid;grid-template-columns:13rem minmax(0,1fr);gap:3rem;padding-top:2rem}
nav{position:sticky;top:1.5rem;align-self:start;font:.82rem/1.5 -apple-system,'Helvetica Neue',Arial,sans-serif}
nav ol{list-style:none;margin:0;padding:0;border-left:1px solid var(--rule)}
nav li a{display:block;padding:.2rem 0 .2rem .8rem;color:var(--mute);text-decoration:none}
nav li a:hover{color:var(--ink)}
main{max-width:42rem;padding-bottom:5rem}
section{padding-top:1.2rem;margin-bottom:2.6rem}
h2{font-size:1.4rem;margin:0 0 .8rem;font-weight:600;line-height:1.25}
h2 .no{color:var(--mute);font-weight:400;margin-right:.5rem}
h3{font-size:1.02rem;margin:1.7rem 0 .4rem;font-weight:600}
p{margin:.7rem 0}
.lede{font-size:1.1rem}
ul,ol.plain{padding-left:1.2rem;margin:.6rem 0}
li{margin:.3rem 0}
table{border-collapse:collapse;width:100%;margin:1rem 0 .4rem;font:.84rem/1.4 -apple-system,'Helvetica Neue',Arial,sans-serif;font-variant-numeric:tabular-nums}
th{text-align:left;font-weight:600;border-bottom:1.5px solid var(--ink);padding:.4rem .6rem .4rem 0;vertical-align:bottom}
td{border-bottom:1px solid var(--rule);padding:.4rem .6rem .4rem 0;vertical-align:top}
th.n,td.n{text-align:right;padding-right:0;padding-left:.8rem}
tr.em td{font-weight:600}
caption,.cap{font:.8rem/1.45 -apple-system,'Helvetica Neue',Arial,sans-serif;color:var(--mute);margin:.3rem 0 1.2rem}
.fig{margin:1.2rem 0 .2rem}
.fig .t{font:600 .86rem -apple-system,'Helvetica Neue',Arial,sans-serif;margin-bottom:.2rem}
svg.chart{width:100%;height:auto;display:block;font-family:-apple-system,'Helvetica Neue',Arial,sans-serif}
.grid{stroke:var(--rule);stroke-width:1}.zero{stroke:var(--ink);stroke-width:1}
.tick{fill:var(--mute);font-size:11px}.axis{fill:var(--mute);font-size:11px}
.lab{fill:var(--ink);font-size:12px}.val{fill:var(--ink);font-size:11.5px}
.bar.base{fill:var(--c)}.bar.ours{fill:var(--a)}.bar.muted{fill:var(--rule)}
.err{stroke:var(--ink);stroke-width:1.2}
.line{fill:none;stroke-width:2}.line.c1{stroke:var(--a)}.line.c2{stroke:var(--b)}.line.c3{stroke:var(--c)}
.dot.c1{fill:var(--a)}.dot.c2{fill:var(--b)}.dot.c3{fill:var(--c)}
.whisk{stroke-width:1.2}.whisk.c1{stroke:var(--a)}.whisk.c2{stroke:var(--b)}.whisk.c3{stroke:var(--c)}
.c1t{fill:var(--a)}.c2t{fill:var(--b)}.c3t{fill:var(--c)}
.note{border-left:3px solid var(--b);padding:.1rem 0 .1rem .9rem;margin:1.2rem 0;color:var(--ink)}
.note p{margin:.4rem 0}
.keys{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0;margin:1.2rem 0;border-top:1px solid var(--ink);border-bottom:1px solid var(--rule)}
.keys div{padding:.7rem .8rem .7rem 0;border-bottom:1px solid var(--rule);font-size:.92rem}
.keys div:nth-last-child(-n+2){border-bottom:0}
.keys b{display:block;font:600 1.35rem -apple-system,'Helvetica Neue',Arial,sans-serif;font-variant-numeric:tabular-nums}
code{font:.85em ui-monospace,Menlo,monospace;background:var(--soft);padding:.05em .3em}
footer{border-top:1px solid var(--rule);padding:1.4rem 0 3rem;color:var(--mute);font-size:.85rem}
@media (max-width:820px){.fig{overflow-x:auto}svg.chart{min-width:560px}.layout{grid-template-columns:1fr;gap:0}nav{position:static;margin-bottom:1rem}nav ol{display:flex;flex-wrap:wrap;gap:.2rem 1rem;border:0}nav li a{padding:0}.keys{grid-template-columns:1fr}.keys div:nth-last-child(2){border-bottom:1px solid var(--rule)}html{font-size:16px}}
"""

SECTIONS = ["Summary", "The problem and the data", "The model and what was fixed", "Results on unseen wells",
            "Blends, climate data and further experiments", "Forecasting known wells", "Physics checks", "Test-suite status", "What the data can and cannot support",
            "Deterministic models", "Open questions and next steps", "Where each number comes from"]
sid = lambda i: f"s{i}"
nav = "".join(f'<li><a href="#{sid(i)}">{i+1}. {esc(t)}</a></li>' for i, t in enumerate(SECTIONS))
def sec(i, body): return f'<section id="{sid(i)}"><h2><span class="no">{i+1}</span>{esc(SECTIONS[i])}</h2>{body}</section>'

S = []
# 1 summary
S.append(sec(0, f"""
<p class="lede">We built a physics-informed neural network (PINN) that predicts groundwater level changes at wells in Karnataka that it has never seen. It is slightly better than the LSTM baseline, and the improvement is small. The main reason is the data, not the model.</p>
<div class="keys">
<div><b>{ms['per_seed_summary']['pooled_nse']['mean']:.3f} / {po['per_seed_summary']['pooled_nse']['mean']:.3f}</b>Pooled test NSE, R6 with GRACE term / PDE only (5 seeds each). LSTM {bl['lstm']['pooled_nse']:.3f}, XGBoost {bl['xgboost_sim']['pooled_nse']:.3f}.</div>
<div><b>{ms['per_seed_summary']['nse_median']['mean']:.3f} / {po['per_seed_summary']['nse_median']['mean']:.3f}</b>Median per-well NSE, same two models. LSTM {bl['lstm']['nse_median']:.3f}.</div>
<div><b>{b['xgboost']['nse_pooled']:.3f} vs {fcs['assim_causal']['nse_pooled']['mean']:.3f}</b>Forecast of known wells, 2020&ndash;21: XGBoost versus R6 with station memory. The PINN does not beat XGBoost here.</div>
<div><b>about 0.3</b>Rough ceiling for unseen wells with the current inputs: a test-label oracle reaches {A['deterministic'][-1][1]:.2f}.</div>
</div>
<p>Four things to take from this report:</p>
<ol class="plain">
<li>The first PINN (R5a) reported a pooled NSE of 0.930, but it was scored on elevation above sea level, not on groundwater change. That number is not comparable to the baselines. Section 3 explains the fix.</li>
<li>After the fix, R6 is better than the LSTM on per-well skill, with a confidence interval that excludes zero. On pooled NSE the gain is small ({ci(bs2['pooled_nse'])} for the PDE-only version), and a plain tree ensemble scores the same within noise.</li>
<li>For forecasting known wells, XGBoost clearly wins. The project's notes attribute this to XGBoost using each well's own history; that explanation was not tested.</li>
<li>Blending models, adding rainfall and soil-wetness data, and training on synthetic data did not push unseen-well skill past about 0.23 (Section 5). The wells are read about four times a year, neighbouring wells disagree, and about 70% of each well's variation is local, so more wells of the same kind help very little (Section 9).</li>
</ol>"""))

# 2 problem & data
S.append(sec(1, f"""
<p>The aim is to predict groundwater level in Karnataka, India, from 2013 to 2022. Inputs are well readings from the Central Ground Water Board (CGWB), GRACE satellite gravity data, and a digital elevation model. The physics is a groundwater-balance equation: storage change equals recharge minus pumping plus lateral flow.</p>
<p>The target is the anomaly <code>dh_m</code>: a well's head minus that well's own 2013&ndash;2019 mean. Absolute head is not used as the target, because it is mostly ground elevation (spatial standard deviation 263.7 m) while the real groundwater swing at a typical well is about 2 m.</p>
{table(["Item","Value"],[
 ["Rows / stations", f"{A['rows']:,} / {A['stations']:,}"],
 ["Train / validation / test stations", "1,034 / 257 / 251"],
 ["Train / validation / test rows", "26,144 / 6,557 / 6,351"],
 ["Split type", "By station: no station or coordinate appears in two splits"],
 ["Readings per station", "16 to 32, median 26"],
 ["Months with any well data", f"{A['months_with_data']} of {A['months_total']} between 2013-01 and 2022-04"],
 ["GRACE", "6 mascons used (2, 3, 5, 6, 8, 9); one value per mascon per month"],
], num_from=9)}
<p class="cap">Sources: <code>backend/data/processed/wells/qa_summary.json</code>, audit finding 6, and the counts in Section 9.</p>
<p>The baselines are an LSTM and an XGBoost model from the same project, plus a regional climatology. All are scored on the same 251 test stations and 6,351 rows.</p>
<p><b>Metrics.</b> NSE (Nash&ndash;Sutcliffe) is 1 for a perfect prediction and 0 for predicting the mean. <em>Pooled NSE</em> scores all test rows together. <em>Median per-well NSE</em> scores each well against its own mean and takes the median over wells, which is harder. KGE is a related score that penalises bias and wrong variability.</p>"""))

# 3 model & fixes
S.append(sec(2, f"""
<p>The final model, R6, is a PirateNet-style network. It takes location, time, elevation features and GRACE values at four time lags, and outputs the head anomaly. A second network gives specific yield, recharge and pumping fields. The training loss has three parts: fit to wells, a groundwater-balance (PDE) residual in physical units, and optionally a soft GRACE mass-balance term.</p>
<p>The first model (R5a) had several problems, found in an audit before any new experiment. Status after R6, from <code>reports/initial_repository_audit.md</code>:</p>
{table(["Problem found in R5a","What it caused","Status in R6"],[
 ["Target was head above sea level, not the anomaly","Reported RMSE 68.4 m and NSE 0.930 measured terrain, not groundwater. Compared with 2.3 m for the baselines.","Fixed: target is <code>dh_m</code>; baselines scored on the same target"],
 ["Per-station bias embedding","Held-out wells always got a zero embedding, so test score fell (0.930 to 0.850)","Not used"],
 ["PDE derivatives in unscaled lat/lon units","About 2.3 times distortion between axes; implausible diffusivity","Fixed: metres, days, cosine-latitude metric"],
 ["GRACE input was one constant vector","The network never saw varying input; recharge could not vary in time","Fixed: GRACE features at four lags; recharge has a monsoon pulse"],
 ["PDE loss clamped at 0.5","Physics gradient was zero; true residual RMSE was 1,441.6","Fixed: no clamp, gradient-norm balancing, regression test"],
 ["Metric called &ldquo;debiased NSE&rdquo; used a global-variance denominator","Inflated value 0.9987","Fixed: now the pooled temporal-anomaly NSE"],
],num_from=9)}
<p>R5a's anomaly NSE, measured the same way as the baselines, is &minus;12.41 pooled and &minus;14.99 median (as recorded in <code>CurrentBest.md</code>).</p>"""))

# 4 results
S.append(sec(3, f"""
<p>Task: predict the anomaly at the 251 stations held out from training. Scores are on 6,351 test rows.</p>
<div class="fig"><div class="t">Pooled NSE on unseen wells (higher is better)</div>{hbar(sim_rows,-0.05,0.30,left=270)}</div>
<p class="cap">Bars for R6 show the mean of five seeds; the line is one standard deviation across seeds. Source: <code>reports/r6_multiseed.json</code>, <code>reports/r6_pdeonly_multiseed.json</code>. Tree ensemble and blend: <code>reports/protocol_exp1_blend.json</code> (5 seeds each).</p>
<div class="fig"><div class="t">Median per-well NSE on unseen wells</div>{hbar(sim_med,-0.05,0.35,left=270)}</div>
{table(["Model","Median per-well NSE","Pooled NSE","RMSE (m)","KGE (median)"],[
 ["Regional climatology",f3(bl['climatology_regional']['nse_median']),f3(bl['climatology_regional']['pooled_nse']),f"{bl['climatology_regional']['rmse']:.3f}",f3(bl['climatology_regional']['kge_median'])],
 ["XGBoost",f3(bl['xgboost_sim']['nse_median']),f3(bl['xgboost_sim']['pooled_nse']),f"{bl['xgboost_sim']['rmse']:.3f}",f3(bl['xgboost_sim']['kge_median'])],
 ["LSTM",f3(bl['lstm']['nse_median']),f3(bl['lstm']['pooled_nse']),f"{bl['lstm']['rmse']:.3f}",f3(bl['lstm']['kge_median'])],
 ("!","R6 with soft GRACE term, 5 seeds",pm(ms,'nse_median'),pm(ms,'pooled_nse'),pm(ms,'rmse'),pm(ms,'kge_median')),
 ("!","R6 PDE only, 5 seeds",pm(po,'nse_median'),pm(po,'pooled_nse'),pm(po,'rmse'),pm(po,'kge_median')),
 ["Tree ensemble, 5 seeds",f"{ss1['trees']['per_well_median_nse']['mean']:.3f} &plusmn; {ss1['trees']['per_well_median_nse']['std']:.3f}",f"{ss1['trees']['pooled_nse']['mean']:.3f} &plusmn; {ss1['trees']['pooled_nse']['std']:.3f}",f"{ss1['trees']['rmse']['mean']:.3f} &plusmn; {ss1['trees']['rmse']['std']:.3f}","n/a"],
 ["Average blend of 4, 5 seeds",f"{ss1['blend_avg']['per_well_median_nse']['mean']:.3f} &plusmn; {ss1['blend_avg']['per_well_median_nse']['std']:.3f}",f"{ss1['blend_avg']['pooled_nse']['mean']:.3f} &plusmn; {ss1['blend_avg']['pooled_nse']['std']:.3f}",f"{ss1['blend_avg']['rmse']['mean']:.3f} &plusmn; {ss1['blend_avg']['rmse']['std']:.3f}","n/a"],
],num_from=1)}
<p class="cap">Mean &plusmn; standard deviation over seeds. KGE for LSTM here is recomputed from predictions (&minus;0.740); the original metrics file reports &minus;0.784. The tree and blend rows come from the shared scorer in Section 5, which reports an absolute-form KGE (Section 5) that is not comparable with this column, so it is not shown here.</p>

<h3>Is the improvement real?</h3>
<p>We resampled the 251 test stations 2,000 times and compared the 5-seed ensemble with the LSTM. The 95% interval is the range the true difference is likely to lie in.</p>
{table(["Ensemble minus LSTM","Pooled NSE","Median per-well NSE","RMSE (m)"],[
 ["R6 with soft GRACE term",f"{ci(bs1['pooled_nse'])} ({verdict(bs1['pooled_nse'])})",f"{ci(bs1['nse_median'])} ({verdict(bs1['nse_median'])})",f"{ci(bs1['rmse'])} ({verdict(bs1['rmse'])})"],
 ["R6 PDE only",f"{ci(bs2['pooled_nse'])} ({verdict(bs2['pooled_nse'])})",f"{ci(bs2['nse_median'])} ({verdict(bs2['nse_median'])})",f"{ci(bs2['rmse'])} ({verdict(bs2['rmse'])})"],
],num_from=1)}
<p>Against the project's XGBoost the differences are larger (PDE only: pooled NSE {ci(bx2['pooled_nse'])}), but XGBoost is the weakest of the learned baselines here, and the project's own tree ensemble (5 seeds) scores about the same as R6: pooled NSE {ss1['trees']['pooled_nse']['mean']:.3f} against {po['per_seed_summary']['pooled_nse']['mean']:.3f}, median per-well NSE {ss1['trees']['per_well_median_nse']['mean']:.3f} against {po['per_seed_summary']['nse_median']['mean']:.3f}.</p>
<div class="note"><p><b>Honest reading.</b> R6 beats the LSTM on per-well skill. On pooled NSE and RMSE the gain is significant for the PDE-only version and not for the version with the soft GRACE term. The differences are a few hundredths of NSE. R6 and a plain tree ensemble are tied: R6 minus trees is {p2['bootstrap_vs_trees_ens']['pinn_pdeonly_ens']['diff_mean']:+.3f} pooled NSE with a 95% interval of [{p2['bootstrap_vs_trees_ens']['pinn_pdeonly_ens']['ci95'][0]:+.3f}, {p2['bootstrap_vs_trees_ens']['pinn_pdeonly_ens']['ci95'][1]:+.3f}], which includes zero.</p>
<p>The soft GRACE term costs about 0.01 pooled NSE. The physics term is therefore not what produces the accuracy; its value is that the fitted fields stay physically plausible (Section 7).</p></div>
<h3>How uneven the skill is across wells</h3>
{table(["Station NSE (R6, run s2)","5th percentile","25th","Median","75th","95th"],[["Value",f"{q['q05']:.2f}",f"{q['q25']:.2f}",f"{q['q50']:.2f}",f"{q['q75']:.2f}",f"{q['q95']:.2f}"]],num_from=1)}
<p>{tr['pct_positive_nse']:.1f}% of test wells have positive NSE. The mean station NSE is {tr['mean_station_nse']:.2f}, far below the median, because the worst wells score far below zero (5th percentile {q['q05']:.2f}).</p>"""))

# ---- new section: blends, climate data, further experiments
def mp(ss, k): return f"{ss[k]['mean']:.3f} &plusmn; {ss[k]['std']:.3f}"
def prow(label, d, em=False):
    cells = [label, mp(d, "pooled_nse"), mp(d, "per_well_median_nse"), f"{d['pooled_kge_abs']['mean']:.3f}",
             f"{d['agg_state_min1']['mean']:.3f}", f"{d['agg_basin_min1']['mean']:.3f}", f"{d['agg_mascon_min1']['mean']:.3f}", f"{d['agg_district_min1']['mean']:.3f}"]
    return ("!",) + tuple(cells) if em else cells
ls = p1["scores"]["lstm_stored"]
lstm_row = ["LSTM (stored baseline, single run)", f"{ls['pooled_nse']:.3f}", f"{ls['per_well_median_nse']:.3f}", f"{ls['pooled_kge_abs']:.3f}",
            f"{ls['agg_state_min1']:.3f}", f"{ls['agg_basin_min1']:.3f}", f"{ls['agg_mascon_min1']:.3f}", f"{ls['agg_district_min1']:.3f}"]
exp_rows = [lstm_row, prow("Tree ensemble", ss1["trees"]), prow("R6 PDE only (arm A, control)", ss2["pinn_pdeonly"]),
    prow("Experiment 1: average blend", ss1["blend_avg"], True), prow("Experiment 1: ridge blend", ss1["blend_ridge"]), prow("Experiment 1: non-negative ridge blend", ss1["blend_nnls"]),
    prow("Experiment 2, arm B: synthetic pretraining, then fine-tune", ss2["synthB"], True), prow("Experiment 2, arm C: synthetic data only", ss2["synthC"]),
    prow("Experiment 3: mascon-scale loss, weight 0.05", ss3["gww005"], True), prow("Experiment 3: weight 0.2", ss3["gww02"]), prow("Experiment 3: weight 0.8", ss3["gww08"])]
bt1 = p1["bootstrap_vs_trees_ens"]; bt2 = p2["bootstrap_vs_trees_ens"]; bt3 = p3["bootstrap_vs_trees_ens"]
cib = lambda d: f"{d['diff_mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
B_A = ss2["synthB"]["pooled_nse"]["mean"] - ss2["pinn_pdeonly"]["pooled_nse"]["mean"]
lv = aggj["levels"]
names = ["R6 PDE-only (ensemble)", "R6 PDE+GRACE (ensemble)", "LSTM", "XGBoost-sim", "Tree ensemble (HistGBDT x3)", "Climatology-regional"]
agg3_rows = [[n] + [f"{lv[l]['scores'][n]['nse']:.3f}" for l in ("state", "mascon_region", "basin", "district")] for n in names]
cells = {l: lv[l]["info"] for l in ("state", "mascon_region", "basin", "district")}
climate_rows = [(k.split(" ", 1)[0], k.split(" ", 1)[1], f"{v['val_pooled']:.3f}", f"{v['test_pooled']:.3f}", f"{v['test_median']:.3f}") for k, v in list(cl_a.items()) + list(cl_b.items())]
bsc = cl_blend["scores"]; bpb = cl_blend["paired_bootstrap_pooled_nse"]
bl_names = ["LSTM", "R6 PDE-only (5-seed mean)", "Trees F0 (no climate)", "Trees F3 (+rain +POWER)", "Blend: R6 + trees F3", "Blend: R6 + trees F3 + trees N2", "Blend: R6 + LSTM + trees F3 + trees N2"]
blend_rows = [[n, f"{bsc[n]['pooled']:.3f}", f"{bsc[n]['median']:.3f}", f"{bsc[n]['rmse']:.3f}"] for n in bl_names]
bcmp = lambda k: f"{bpb[k][0]:+.3f} [{bpb[k][1][0]:+.3f}, {bpb[k][1][1]:+.3f}]"

S.append(sec(4, f"""
<p>After R6, a second set of experiments tried to push unseen-well skill past the tree and LSTM baselines. None of them did. This section reports each experiment, the new aggregate scores, and the climate-data test.</p>
<h3>Three experiments on a shared scorer</h3>
<p>All three use one scoring code path (<code>src/training/protocol_eval.py</code>), the same 251 test wells and 5 seeds per setting, and a paired bootstrap over wells. Blend weights are fitted on the validation wells only.</p>
<ul>
<li><b>Experiment 1, stacked blend.</b> Average, ridge-weighted and non-negative-ridge blends of R6 (PDE only), the tree ensemble, an LSTM and a basin-month mean.</li>
<li><b>Experiment 2, synthetic pretraining.</b> Arm B pretrains R6 on synthetic data from a fitted simulator, then fine-tunes on the wells. Arm C trains on the synthetic data only.</li>
<li><b>Experiment 3, mascon-scale loss.</b> An extra loss term that matches the mean predicted storage over each GRACE mascon, at weights 0.05, 0.2 and 0.8.</li>
</ul>
{table(["Model (5 seeds, mean &plusmn; sd)","Pooled NSE","Per-well median NSE","Abs. KGE","State","Basin","Mascon","District"], exp_rows, num_from=1)}
<p class="cap">The last four columns are NSE of regional averages under the every-cell rule: any region-month with at least one well counts. Abs. KGE is the shared scorer's KGE variant that divides the bias term by the observed standard deviation, which stays defined when the mean anomaly is near zero. The standard KGE in Section 4 is a different number. Source: <code>reports/protocol_exp1_blend.json</code>, <code>protocol_exp2_synth.json</code>, <code>protocol_exp3_gwells.json</code>.</p>
<div class="note"><p><b>All three experiments fail the plan's success rule: nothing beats the tree ensemble outside seed noise.</b></p>
<ul>
<li><b>Experiment 1:</b> the seed-ensemble average blend minus the tree ensemble is {cib(bt1['blend_avg_ens'])} pooled NSE. The interval includes zero. Ridge weights are about 0.5 to 0.6 on R6, about 0.5 on trees and near zero on the LSTM and basin mean (<code>reports/blend_weights.json</code>), so the members make the same errors.</li>
<li><b>Experiment 2:</b> arm B minus arm A is {B_A:+.4f} pooled NSE, well inside the seed spread of 0.004 to 0.006. Arm C scores like arm A because the simulator is the fitted R6 itself, so it adds no new information.</li>
<li><b>Experiment 3:</b> pooled, state, basin and mascon NSE all fall as the weight rises (pooled 0.206, 0.199, 0.180). The validation set prefers 0.05, which ties the control on test.</li>
</ul></div>
<h3>Skill at region and state level</h3>
<p>Averaging many wells cancels local noise, so every model scores far higher on regional means than on single wells. With the every-cell rule, a region-month with a single well counts, and such cells are noisy; the table below drops cells with fewer than three wells.</p>
{table(["NSE of regional monthly average, cells with 3+ wells","State","Mascon","Basin","District"], agg3_rows, num_from=1)}
<p class="cap">Cells scored: state {cells['state']['n_cells']}, mascon {cells['mascon_region']['n_cells']} (6 mascons), basin {cells['basin']['n_cells']} (5 basins), district {cells['district']['n_cells']} (15 districts). The median number of wells per cell is {cells['state']['median_stations_per_cell']:.0f}, {cells['mascon_region']['median_stations_per_cell']:.0f}, {cells['basin']['median_stations_per_cell']:.0f} and {cells['district']['median_stations_per_cell']:.0f}. Source: <code>reports/aggregate_scores.json</code>. The tree ensemble here is a refit by the PINN thread, so its numbers differ slightly from the 5-seed rows above.</p>
<p>At state level all models land between 0.81 and 0.87, and even the climatology reaches 0.64, because the seasonal cycle dominates. At mascon, basin and district level the tree ensemble leads R6, and R6 leads the LSTM. At state level the LSTM is highest (0.865).</p>
<h3>Does rainfall or soil-wetness data help?</h3>
<p>We downloaded CHIRPS monthly rainfall (0.05&deg;) and NASA POWER monthly soil wetness (root zone and top layer), temperature, evapotranspiration and humidity (about 0.5&deg;), 2011 to 2022, into <code>data_external/</code>. Each well got the nearest valid cell. Features per reading: this month, lags, rolling sums or means, last monsoon total and anomalies. Tree models were tuned on the validation wells (14 random settings each) and scored once on the test wells.</p>
{table(["Set","Features","Validation pooled NSE","Test pooled NSE","Test per-well median NSE"], climate_rows, num_from=2)}
<p class="cap">F0 and N0 are the same baseline (location, month, calendar time, GRACE) tuned in two separate runs. Source: <code>climate_test/results.json</code> and <code>results_neighbors.json</code>.</p>
<p>No climate feature set moves the score outside noise. Adding rainfall and POWER to the baseline gives {bcmp("Trees F3 (+rain +POWER) minus Trees F0 (no climate)")} pooled NSE. Rainfall alone, with no GRACE and no calendar time (F6), reaches 0.200, so it substitutes for those inputs but adds nothing on top. Regional climate is already captured by GRACE and the month.</p>
<h3>Best blend and what it can claim</h3>
<p>We also averaged R6 with the climate-aware trees. This is a separate blend from Experiment 1.</p>
{table(["Model","Pooled NSE","Per-well median NSE","RMSE (m)"], blend_rows, num_from=1)}
<p>The best of the three blends is R6 plus trees F3 plus trees N2: pooled NSE {bsc["Blend: R6 + trees F3 + trees N2"]["pooled"]:.3f}. It beats R6 alone by {bcmp("Blend: R6 + trees F3 + trees N2 minus R6 PDE-only (5-seed mean)")} and the LSTM by {bcmp("Blend: R6 + trees F3 + trees N2 minus LSTM")}, but not the climate-free trees: {bcmp("Blend: R6 + trees F3 + trees N2 minus Trees F0 (no climate)")}.</p>
<div class="note"><p><b>Honest reading.</b> Blends reach 0.227 to 0.230 pooled NSE and 0.28 to 0.29 per-well median. That is a real gain over R6 or the LSTM alone, and not distinguishable from the tree ensemble. We looked at three blend variants on the test wells, so 0.230 is slightly optimistic. Every approach lands in the same 0.21 to 0.23 band, which matches the ceiling estimated in Section 9.</p></div>
"""))

# 5 forecast
S.append(sec(5, f"""
<p>Task: for wells that were observed up to December 2019, predict their level in January 2020, November 2020 and January 2021. This is 2,529 rows. Scores are pooled over all rows; per-well scores use the 160 wells observed in all three months. GRACE is frozen at the issue date, so the model never sees future gravity data.</p>
<div class="fig"><div class="t">Pooled NSE of head, forecast of known wells (higher is better)</div>{hbar(fc_rows,-0.10,0.50)}</div>
<p class="cap">R6 is the mean of 3 seeds with one standard deviation. Source: <code>reports/r6_forecast.json</code>.</p>
{table(["Model","Pooled NSE","RMSE head (m)","Pooled anomaly NSE","Median anomaly NSE"],[
 ["Climatology",f3(b['climatology']['nse_pooled']),f"{b['climatology']['rmse_head_m']:.3f}",f3(b['climatology']['temporal_anomaly_nse_pooled']),f3(b['climatology']['temporal_anomaly_nse_median'])],
 ["Persistence",f3(b['persistence']['nse_pooled']),f"{b['persistence']['rmse_head_m']:.3f}",f3(b['persistence']['temporal_anomaly_nse_pooled']),f3(b['persistence']['temporal_anomaly_nse_median'])],
 ["XGBoost",f3(b['xgboost']['nse_pooled']),f"{b['xgboost']['rmse_head_m']:.3f}",f3(b['xgboost']['temporal_anomaly_nse_pooled']),f3(b['xgboost']['temporal_anomaly_nse_median'])],
 ("!","R6 plus station memory, 3-seed ensemble",f3(fc['ensemble_assimilated_causal']['nse_pooled']),f"{fc['ensemble_assimilated_causal']['rmse_head_m']:.3f}",f3(fc['ensemble_assimilated_causal']['temporal_anomaly_nse_pooled']),f3(fc['ensemble_assimilated_causal']['temporal_anomaly_nse_median'])),
 ("!","R6 field alone, 3-seed ensemble",f3(fc['ensemble_field_causal']['nse_pooled']),f"{fc['ensemble_field_causal']['rmse_head_m']:.3f}",f3(fc['ensemble_field_causal']['temporal_anomaly_nse_pooled']),f3(fc['ensemble_field_causal']['temporal_anomaly_nse_median'])),
],num_from=1)}
<div class="note"><p><b>R6 does not beat XGBoost on this task.</b> Pooled NSE is {fcs['assim_causal']['nse_pooled']['mean']:.3f} &plusmn; {fcs['assim_causal']['nse_pooled']['std']:.3f} for R6 with station memory against {b['xgboost']['nse_pooled']:.3f} for XGBoost.</p>
<p>The gap is smaller when only changes are scored: anomaly NSE is {b['xgboost']['temporal_anomaly_nse_pooled']:.3f} for XGBoost against {fc['ensemble_assimilated_causal']['temporal_anomaly_nse_pooled']:.3f} for the R6 ensemble, but the R6 median per-well anomaly NSE ({fc['ensemble_assimilated_causal']['temporal_anomaly_nse_median']:.3f}) is below XGBoost's ({b['xgboost']['temporal_anomaly_nse_median']:.3f}). The project's notes say XGBoost uses station-level information that the PINN does not see; we did not run the test that would confirm this.</p></div>
<h3>GRACE drought-index forecast</h3>
<p>A separate, simpler model forecasts a GRACE-based drought index (GGDI) by damped persistence. It was not run with R6. Source: <code>backend/results/forecast_eval.json</code>.</p>
{table(["Lead (months)","Skill vs persistence","CRPS","Coverage of 90% interval"],[
 ["1","+0.114","0.339","0.899"],["2","+0.183","0.431","0.862"],["3","+0.198","0.449","0.838"]],num_from=1)}
<p>The intervals are slightly too narrow at leads 2 and 3. Mean GGDI over 2016&ndash;19 is &minus;1.19 (drought threshold &minus;0.5), as recorded in <code>CurrentBest.md</code>.</p>"""))

# 6 physics
S.append(sec(6, f"""
<p>These are checks on the fitted fields of the best-validation run (<code>{phys_run}</code>), from <code>reports/physics_metrics.json</code>. They tell you whether the model is physically sensible, not whether it is accurate.</p>
{table(["Check","Value","Reading"],[
 ["PDE residual (non-dimensional RMSE)",f"{ph['P1_pde_rmse_nd']:.2f}","Below the gate of 0.8: the balance equation is mostly satisfied"],
 ["Specific yield, range / mean",f"{ph['P6_sy_min']:.4f} to {ph['P6_sy_max']:.4f} / {ph['P6_sy_mean']:.4f}","Plausible for hard-rock aquifers; spatial standard deviation only {:.4f}".format(ph['P6_sy_spatial_std'])],
 ["Recharge, monsoon / dry (mm per day)",f"{ph['P5_recharge_monsoon_mm_day']:.3f} / {ph['P5_recharge_dry_mm_day']:.3f}",f"Ratio {ph['P5_monsoon_over_dry_ratio']:.1f}: recharge is concentrated in the monsoon"],
 ["Storage change explained by recharge minus pumping",f"{ph['P2_physical_RminusP_explains_frac']*100:.0f}%","The rest is carried by a penalised discrepancy term"],
 ["Annual water-balance closure error",f"{ph['P4_annual_balance_rel_err_mean']*100:.0f}%","Not closed"],
 ["Storage vs GRACE groundwater: correlation",f"{ph['P3_corr_storage_vs_gws']:.2f}","Moderate"],
 ["GRACE amplification factor",f"{ph['P3_eta_storage_amplification']:.1f}","Wells show about one quarter of the amplitude GRACE implies"],
 ["GRACE fit RMSE",f"{ph['P3_rmse_gws_mm']:.0f} mm","{:.1f} times GRACE's stated uncertainty".format(ph['P3_rmse_over_gws_sigma'])],
],num_from=9)}
<p>The model passes the checks that the physics should be finite, monsoon-seasonal and within a plausible range. It does not close the annual water balance, and recharge minus pumping explains little more than a third of storage change. Diffusion is only 0.3% of the storage flux, so at this scale the PDE acts as a storage balance, not as a flow model.</p>
<h3>Can recharge and pumping be separated at all?</h3>
<p>A synthetic test with known answers gives the limit. With a 2 m observation noise (about the real level), a per-well regression recovers recharge with 117% error and pumping with 83% error (<code>CurrentBest.md</code>, Part 5). The identifiability matrix has condition number {J('test_results.json')['summary']['svd_identifiability']['condition_number']:.1f}, and half of the parameter space is unconstrained by the data. With this data, separate recharge and pumping numbers should not be trusted.</p>"""))

# 7 tests
S.append(sec(7, f"""
<p>The full validation suite was last run on 2026-12-01 against the best-validation run, and now also includes tests of the shared scoring protocol. Source: <code>reports/junit.xml</code>, <code>reports/test_results.json</code>.</p>
{table(["Passed","Skipped","Failed","Errors","Total","Run time"],[[str(jt['passed']),str(jt['skipped']),str(jt['failures']),str(jt['errors']),str(jt['tests']),f"{jtime:.0f} s"]],num_from=0)}
<p>The suite covers split leakage, derivative and PDE correctness, parameter bounds, synthetic recovery, robustness to noise and gaps, fair baseline comparison, ablations, seed stability and the R6 gates. The two skips:</p>
<ul><li>Per-station bias audit: not applicable, because R6 has no station embedding.</li>
<li>External datasets A&ndash;E (NWDP telemetry, extra CGWB, CSR GRACE, USGS, ERA5-Land): none is in <code>backend/data/external/</code>, so the check is skipped. R6 itself has never been tested on outside data. Rainfall and soil-wetness grids were tested separately with tree models only (Section 5). This is an untested claim, not a pass.</li></ul>"""))

# 8 data limits
S.append(sec(8, f"""
<p>This section answers a direct question: is the amount of data the limit? Mostly not. The limit is what each reading can tell you. All numbers are measured on <code>wells_monthly.csv</code>; the scripts are in <code>frontend/analysis/</code>.</p>
<h3>The record is quarterly, not monthly</h3>
<div class="fig"><div class="t">Rows by calendar month (all years, all stations)</div>{colbar(list(A['cal_rows'].items()))}</div>
<p>Only {A['months_with_data']} of {A['months_total']} months have any reading, and almost every reading falls in January, May, August or November. A median well has 26 readings over about 8 years; its fill rate is 0.29 of the months it spans. Only one pair of readings in the whole file is one month apart, so month-to-month dynamics cannot be learned. The earlier test of a sequence model on 181 region-month samples was limited for this reason.</p>
<h3>Noise and overlap</h3>
{table(["Quantity","Measured"],[
 ["Correlation of two readings from one well, 3 months apart","0.22 (0.38 after removing the seasonal cycle)"],
 ["Independent readings per well (from autocorrelation)","about 17 of 26"],
 ["Correlation of wells less than 1 km apart (centred anomaly)","0.52"],
 ["Same, 50 to 100 km apart / 100 to 150 km apart","0.43 / 0.34"],
 ["Mean correlation between random pairs of wells","0.25, so the 1,542 wells act like about 4 independent wells for the shared signal (about 8 after removing seasons)"],
 ["Test well to nearest training well, median","18.1 km (quartiles 11.2 and 26.6 km)"],
 ["Variance of a well's change explained by: statewide monthly mean / basin monthly mean","17.8% / 25.4%"],
 ["GRACE mascon storage, single slope, pooled","17.6% (the derived groundwater series: 0.4%)"],
],num_from=9)}
<h3>GRACE is regional</h3>
<p>The raw GRACE signal tracks the average of many wells in a mascon well (correlation 0.83 to 0.93 in each of the six mascons, 22 to 25 months each), but it explains only 17.6% of a single well. The derived groundwater series (soil moisture removed) tracks the well average worse than the raw signal in every mascon, and correlates negatively in mascon 5 (&minus;0.34). 27 of the 112 months have no GRACE solution, including all of 2017-07 to 2018-05, and 2015-04 holds two solutions.</p>
<p>Using mascon bounding boxes, 324 stations fall in mascons 1 and 4, which the project excludes, so about a quarter of the wells (all in train or validation) get no direct GRACE input. The boxes overlap, so treat this count as approximate.</p>
<h3>Quality</h3>
<p>No duplicates, no negative depths, 6 zero-depth readings. 261 readings (0.7%) lie more than 5 robust standard deviations from their well's median, and 33 are in the test set. Removing those test rows moves the boosting model's NSE from 0.201 to 0.196. The 1.1% of test rows that carry 40% of the squared error are mostly real, large swings at high-variance wells, not bad data.</p>
<h3>Would more wells help?</h3>
<div class="fig"><div class="t">Pooled test NSE against the number of training stations used</div>{lc_chart}</div>
{table(["Training stations","Boosted trees","Month effect only","Nearest wells (IDW)"],lc_rows,num_from=1)}
<p class="cap">Five random subsets per size (one at 1,034). Source: <code>frontend/data/learning_curve.csv</code>.</p>
<p>The boosting curve flattens: from 620 to 1,034 stations it gains 0.02. A saturating fit puts the plateau near 0.26, with about 0.22 predicted at twice the stations. That extrapolation is rough. Copying neighbouring wells fails (NSE about 0.04), which confirms the noise is local.</p>
<div class="note"><p><b>The ceiling.</b> A baseline that cheats by using the test wells' own labels (their basin monthly mean, or their own seasonal cycle) reaches pooled NSE 0.29 and 0.30. Unseen-well skill of 0.20 to 0.23 is therefore already most of what these inputs allow. Going well past 0.3 will need new inputs, not a bigger network.</p></div>
<h3>Data that would help most</h3>
<ol class="plain">
<li><b>Monthly or finer well readings.</b> CGWB's telemetric loggers (DWLR) report every 6 hours according to CGWB, though the portal lists them as daily. This would remove the biggest gap. How many Karnataka stations exist and how long their history is has not been checked.</li>
<li><b>Local drivers of each well.</b> Gridded rainfall (CHIRPS) and NASA POWER soil wetness, temperature, evapotranspiration and humidity were tested and added nothing (Section 5). Not yet tested: finer rain-gauge data (KSNDMC reports about 6,500 telemetric gauges; open hobli files cover only 2020 to 2024), pumping and irrigation proxies, land use, aquifer type.</li>
<li><b>Better use of the GRACE data already in hand:</b> include mascons 1 and 4, re-check the soil-moisture removal, fill 2017&ndash;18.</li>
<li><b>More wells only where coverage is thin.</b> Mascon 8 has 25 training wells.</li>
</ol>
<p>CHIRPS and NASA POWER have been downloaded and tested. The telemetric well records, KSNDMC gauges, ERA5-Land, IMD grids and the other external datasets have not. The project's own inventory in <code>reports/external_dataset_inventory.md</code> still lists its five candidates as &ldquo;not downloaded, inconclusive&rdquo;.</p>"""))

# 9 deterministic
S.append(sec(9, f"""
<p>Could a deterministic model do the job instead? A fixed water-balance rule (anomaly = GRACE storage times one scale) scores 0.14 pooled NSE with a single fitted number. That scale corresponds to a specific yield of about 0.13. It covers 4,613 of the 6,351 test rows, since the rest lie outside the valid GRACE mascons or fall in months without a solution.</p>
<div class="fig"><div class="t">Pooled NSE on the 251 unseen test wells; parameters fitted on training wells only</div>{hbar(det_rows,-0.05,0.35,left=300)}</div>
{table(["Model","Pooled NSE","Median per-well NSE"],[(l,f3(p),f3(m)) if "Ceiling" not in l else ("!",l,f3(p),f3(m)) for l,p,m in A['deterministic']],num_from=1)}
<p class="cap">Source: <code>frontend/analysis/06_deterministic_baselines.py</code>. Rows scored: 6,351 except the GRACE rows (4,613).</p>
<p>Deterministic rules capture the shared regional signal, which is about a quarter of the variance, and nothing more. They are useful as a baseline or as a built-in constraint that the network learns the remainder of. They cannot raise the ceiling. A real recharge-minus-pumping budget needs rainfall and pumping data that the project does not have.</p>
<p><b>KEV-4B</b> is a local model the project planned to use as a gate for training proposals (<code>Handoff.md</code>). It is not a groundwater predictor, and the project records that it was not used.</p>"""))

# 10 open questions
S.append(sec(10, """
<ul>
<li><b>Does the PINN add anything over trees?</b> Not measurably: the 5-seed tree ensemble and R6 are tied within noise, and blending them does not beat the trees outside noise (Section 5). The physics checks (Section 7) are the case for R6, not accuracy.</li>
<li><b>Why does XGBoost forecast so much better?</b> Test whether its advantage is mostly the station's own level, by giving R6 the same information in a fair way.</li>
<li><b>Does any other external data help?</b> Rainfall and soil-wetness grids did not. The remaining candidates (telemetric well logs, finer rain gauges, ERA5-Land, pumping and land-use data) are untested. Each needs the same checks as the current data (counts, gaps, outliers, overlap with the 1,542 stations) and a test of whether it raises the held-out score of simple models.</li>
<li><b>Is the soil-moisture-removed GRACE series worse than raw GRACE?</b> The comparison with well averages says so in every mascon. A direct comparison inside the model is not yet run. The mascon-scale loss (Experiment 3) made results worse as its weight rose, which is consistent with a weak GRACE constraint at this scale.</li>
<li><b>Can recharge and pumping be separated?</b> Not with this data; the synthetic test says 83% to 117% error at realistic noise.</li>
<li><b>Gaps in the record:</b> GGDI forecasting with R6 was not run, and the R5b, R5c and R5d variants were not built.</li>
</ul>"""))

# 11 provenance
S.append(sec(11, """
<table><thead><tr><th>Numbers</th><th>File</th></tr></thead><tbody>
<tr><td>R6 results, bootstrap tests</td><td><code>reports/r6_multiseed.json</code>, <code>reports/r6_pdeonly_multiseed.json</code></td></tr>
<tr><td>Baselines (recomputed from predictions)</td><td>same two files, <code>backend/results/predictions_wells.csv</code> upstream</td></tr>
<tr><td>Station quantiles, test-suite summary</td><td><code>reports/test_results.json</code>, <code>reports/junit.xml</code></td></tr>
<tr><td>Forecast</td><td><code>reports/r6_forecast.json</code></td></tr>
<tr><td>GGDI forecast</td><td><code>backend/results/forecast_eval.json</code></td></tr>
<tr><td>Physics metrics</td><td><code>reports/physics_metrics.json</code></td></tr>
<tr><td>Blends, synthetic pretraining, mascon-scale loss, aggregate scores</td><td><code>reports/protocol_exp1_blend.json</code>, <code>protocol_exp2_synth.json</code>, <code>protocol_exp3_gwells.json</code>, <code>blend_weights.json</code>, <code>aggregate_scores.json</code></td></tr>
<tr><td>Climate-data test, climate-aware blend</td><td><code>climate_test/results.json</code>, <code>results_neighbors.json</code>, <code>blend_results.json</code>; data in <code>data_external/</code> (CHIRPS via NOAA ERDDAP, NASA POWER)</td></tr>
<tr><td>R5a problems and status</td><td><code>reports/initial_repository_audit.md</code></td></tr>
<tr><td>R5a anomaly NSE, synthetic twin, GGDI mean</td><td><code>CurrentBest.md</code> (written notes; no separate result file)</td></tr>
<tr><td>Data-limits numbers</td><td><code>frontend/analysis/01&ndash;06</code> run on <code>backend/data/processed</code>; learning curve in <code>frontend/data/learning_curve.csv</code></td></tr>
<tr><td>External sources not downloaded (DWLR, KSNDMC, CGWB)</td><td>Web search on 2026-12-01; descriptions only, not verified against our data</td></tr>
</tbody></table>
<p class="cap">Run <code>python3 frontend/build.py</code> to regenerate this page from the report files.</p>"""))

HTML = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Groundwater head in Karnataka: results and limits</title>
<style>{CSS}</style></head>
<body>
<header><div class="wrap">
<h1>Predicting groundwater level in Karnataka with a physics-informed network</h1>
<p>Results, what they mean, and what the data allows. Advanced Algorithms project, data 2013&ndash;2022, results as of 1 December 2026. <a href="explore.html">Open the interactive explorer (single well, region, state)</a>.</p>
</div></header>
<div class="wrap layout">
<nav aria-label="Sections"><ol>{nav}</ol></nav>
<main>{"".join(S)}</main>
</div>
<footer><div class="wrap">Static page, no external requests. Built by <code>frontend/build.py</code> from files in <code>reports/</code> and <code>frontend/data/</code>.</div></footer>
</body></html>"""
(FE / "index.html").write_text(HTML, encoding="utf-8")
print("wrote", FE / "index.html", len(HTML), "bytes")
