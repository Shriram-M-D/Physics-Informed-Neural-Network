import { useState } from "react";
import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { useStore } from "../store";

const TRACK_LABEL: Record<string, string> = { A: "A · fully ungauged", B: "B · semi-gauged", C: "C · forecasting" };
const TRACK_TONE: Record<string, "accent" | "warn" | "ok"> = { A: "accent", B: "warn", C: "ok" };
const SIG_LABEL: Record<string, string> = {
  trackA_equal: "Track A ensemble",
  trackA_weight: "Track A weighted",
  nb20: "nb20 (in-region 20 km)",
  trackB_equal: "Semi-gauged ensemble",
  trackB_weight: "Semi-gauged weighted",
};

export default function Models() {
  const models = useAsync(() => api.models(), []);
  const preds = useAsync(() => api.predictions(), []);
  const [tab, setTab] = useState<"board" | "pred" | "ablation" | "sig">("board");
  const { model, setModel } = useStore();
  const c = chartColors();

  if (models.loading) return <Spinner label="Loading model registry…" />;
  if (models.error) return <ErrorState msg={models.error} />;
  if (!models.data) return null;

  const board = models.data.leaderboard;
  const tracks = ["A", "B", "C"];
  const selected = preds.data?.models.includes(model) ? model : preds.data?.default_model;

  // per-station NSE histogram for selected model (computed inline: no hooks after early returns)
  const nseVals = selected ? (preds.data?.per_station[selected]?.map((s) => s.nse).filter((v): v is number => v != null) ?? []) : [];
  const nseHist = Array.from({ length: 21 }, (_, i) => {
    const lo = -1 + i * 0.1;
    return { bin: lo.toFixed(1), count: nseVals.filter((v) => v >= lo && v < lo + 0.1).length };
  });

  const scatter = (selected && preds.data?.scatter_by_model?.[selected]) || preds.data?.scatter || [];
  const residVals = scatter.map((p) => p.obs - p.pred);
  const residHist = Array.from({ length: 31 }, (_, i) => {
    const b = -15 + i;
    return { bin: b, count: residVals.filter((v) => v >= b && v < b + 1).length };
  });

  return (
    <div className="fade-in">
      <SectionHeader
        title="AI model intelligence centre"
        desc="Every model scored on the same 251 spatially held-out wells. Fully-ungauged (A), semi-gauged (B) and forecasting (C) are kept strictly separate."
      >
        <Badge tone="accent">251 held-out wells</Badge>
        <Badge>target dh_m</Badge>
      </SectionHeader>

      <div className="panel mb-3 flex w-fit p-1">
        {([["board", "Leaderboard"], ["pred", "Predictions & errors"], ["ablation", "Ablation"], ["sig", "Significance"]] as const).map(([t, l]) => (
          <button key={t} onClick={() => setTab(t as any)}
            className={`rounded-md px-3 py-1 text-xs ${tab === t ? "bg-accent/15 text-accent" : "text-muted"}`}>{l}</button>
        ))}
      </div>

      {tab === "board" && (
        <>
          {tracks.map((tr) => {
            const rows = board.filter((r) => r.track === tr);
            if (!rows.length) return null;
            return (
              <Panel key={tr} className="mb-3">
                <PanelTitle title={TRACK_LABEL[tr]} right={<Badge tone={TRACK_TONE[tr]}>{rows.length} models</Badge>} />
                <table className="w-full text-[12px]">
                  <thead><tr className="text-left text-muted">
                    <th className="pb-1">Model</th><th className="pb-1 text-right">Pooled NSE</th>
                    <th className="pb-1 text-right">Per-well</th><th className="pb-1 text-right">RMSE</th>
                    <th className="pb-1 text-right">KGE</th><th className="pb-1">Note</th>
                  </tr></thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.model} className="border-t border-line/60">
                        <td className="py-1.5 text-ink">{r.model}</td>
                        <td className={`mono text-right font-semibold ${r.pooled_nse != null && r.pooled_nse > 0.225 ? "text-accent" : "text-ink"}`}>{fmt.f(r.pooled_nse, 4)}</td>
                        <td className="mono text-right text-muted">{fmt.f(r.per_well_nse, 3)}</td>
                        <td className="mono text-right text-muted">{fmt.f(r.rmse, 3)}</td>
                        <td className="mono text-right text-muted">{fmt.f(r.kge, 3)}</td>
                        <td className="text-[11px] text-muted">{r.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Panel>
            );
          })}
          <Panel>
            <PanelTitle title="Reference" sub="the baseline to beat" />
            <div className="grid grid-cols-2 gap-2 text-[12px] md:grid-cols-4">
              <Ref k="Baseline (HistGBDT)" v={`${fmt.f((models.data.baseline as any)?.pooled_nse, 4)} NSE`} />
              <Ref k="Baseline RMSE" v={`${fmt.f((models.data.baseline as any)?.rmse, 3)} m`} />
              <Ref k="Per-well NSE" v={`${fmt.f((models.data.baseline as any)?.per_well_median_nse, 4)}`} />
              <Ref k="Test rows" v={`${fmt.n((models.data.baseline as any)?.n_test_rows)}`} />
            </div>
          </Panel>
        </>
      )}

      {tab === "pred" && preds.data && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <Panel className="lg:col-span-2">
            <PanelTitle title="Prediction vs observation" sub="each point is a test well-quarter; ideal is the 1:1 line"
              right={
                <select value={selected} onChange={(e) => setModel(e.target.value)}
                  className="rounded-lg border border-line bg-panel px-2 py-1 text-[11px] text-ink">
                  {preds.data.models.map((m) => <option key={m} value={m}>{m}</option>)}
                </select>} />
            <EChart height={340} option={{
              grid: { left: 46, right: 20, top: 20, bottom: 40 },
              tooltip: { formatter: (p: any) => `obs ${p.value[0].toFixed(2)} · pred ${p.value[1].toFixed(2)}` },
              xAxis: { type: "value", name: "observed Δh (m)", nameLocation: "middle", nameGap: 26 },
              yAxis: { type: "value", name: "predicted Δh (m)" },
              series: [
                { type: "scatter", data: scatter.map((p) => [+p.obs.toFixed(2), +p.pred.toFixed(2)]),
                  symbolSize: 3, itemStyle: { color: "rgba(56,189,248,0.45)" } },
                { type: "line", data: [[-20, -20], [20, 20]], showSymbol: false,
                  lineStyle: { color: c.warn, type: "dashed", width: 1.5 }, tooltip: { show: false } },
              ],
            }} />
          </Panel>
          <Panel>
            <PanelTitle title="Residual distribution" sub="observed − predicted (m)" />
            <EChart height={240} option={{
              grid: { left: 40, right: 16, top: 16, bottom: 30 },
              tooltip: {},
              xAxis: { type: "category", data: residHist.map((h) => h.bin), axisLabel: { fontSize: 8, interval: 4 } },
              yAxis: { type: "value" },
              series: [{ type: "bar", data: residHist.map((h) => h.count),
                itemStyle: { color: c.accent2, borderRadius: [2, 2, 0, 0] } }],
            }} />
          </Panel>
          <Panel>
            <PanelTitle title="Per-station NSE distribution" sub="how many wells each model explains well" />
            <EChart height={240} option={{
              grid: { left: 40, right: 16, top: 16, bottom: 30 },
              tooltip: {},
              xAxis: { type: "category", data: nseHist.map((h) => h.bin), axisLabel: { fontSize: 8, interval: 3 } },
              yAxis: { type: "value" },
              series: [{ type: "bar", data: nseHist.map((h) => h.count),
                itemStyle: { color: (p: any) => (parseFloat(nseHist[p.dataIndex].bin) >= 0 ? c.ok : c.danger), borderRadius: [2, 2, 0, 0] } }],
            }} />
          </Panel>
        </div>
      )}

      {tab === "ablation" && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <Panel>
            <PanelTitle title="Feature-group ablation" sub="adding feature groups to the 13-feature baseline" />
            <EChart height={320} option={{
              grid: { left: 120, right: 30, top: 12, bottom: 24 },
              tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
              xAxis: { type: "value", name: "pooled NSE", min: 0.15, max: 0.24 },
              yAxis: { type: "category", data: Object.keys(models.data.ablation).reverse(), axisLabel: { fontSize: 10 } },
              series: [{ type: "bar", data: Object.values(models.data.ablation).map((a) => a.pooled_nse).reverse(),
                itemStyle: { color: (p: any) => (p.value >= 0.225 ? c.ok : c.danger), borderRadius: [0, 3, 3, 0] },
                label: { show: true, position: "right", color: c.text, fontSize: 9, formatter: (p: any) => p.value.toFixed(3) } }],
            }} />
            <p className="mt-1 text-[10px] text-muted">Rainfall, geology and harmonics all reduce test NSE — a generalisation failure, not missing signal.</p>
          </Panel>
          <Panel>
            <PanelTitle title="Feature-group sizes" sub="number of predictors per configuration" />
            <div className="space-y-1.5 text-[12px]">
              {Object.entries(models.data.ablation).map(([k, v]) => (
                <div key={k} className="flex items-center justify-between border-b border-line/50 py-1">
                  <span className="text-ink">{k}</span>
                  <span className="mono text-muted">{v.n_feats} feats · {fmt.f(v.pooled_nse, 4)} NSE</span>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {tab === "sig" && models.data.significance && (
        <Panel>
          <PanelTitle title="Statistical significance vs baseline" sub="paired bootstrap over 251 test wells, 2000 resamples" />
          <table className="w-full text-[12px]">
            <thead><tr className="text-left text-muted">
              <th className="pb-1">Model</th><th className="pb-1 text-right">Δ NSE</th>
              <th className="pb-1 text-right">95% CI</th><th className="pb-1 text-right">P(better)</th><th className="pb-1">Verdict</th>
            </tr></thead>
            <tbody>
              {Object.entries(models.data.significance).map(([k, s]) => (
                <tr key={k} className="border-t border-line/60">
                  <td className="py-1.5 text-ink">{SIG_LABEL[k] ?? k}</td>
                  <td className="mono text-right text-ink">{fmt.sign(s.mean_diff, 4)}</td>
                  <td className="mono text-right text-muted">[{fmt.sign(s.ci95[0], 3)}, {fmt.sign(s.ci95[1], 3)}]</td>
                  <td className="mono text-right text-muted">{fmt.f(s.p_new_better, 3)}</td>
                  <td className="text-right">
                    {s.ci95[0] > 0 ? <Badge tone="ok">significant</Badge> : <Badge tone="warn">marginal</Badge>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-[10px] text-muted">Δ is relative to the reproduced HistGBDT baseline (0.225). Track B includes a monitored-neighbour component and is not comparable to Track A.</p>
        </Panel>
      )}
    </div>
  );
}

function Ref({ k, v }: { k: string; v: string }) {
  return <div className="rounded-lg bg-panel2 px-2.5 py-2"><div className="text-[10px] uppercase tracking-wide text-muted">{k}</div><div className="mono mt-0.5 text-ink">{v}</div></div>;
}
