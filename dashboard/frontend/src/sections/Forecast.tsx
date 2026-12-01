import { useMemo, useState } from "react";
import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { Download } from "lucide-react";

const PALETTE = ["#2dd4bf", "#38bdf8", "#f59e0b", "#a78bfa", "#f472b6", "#22c55e"];

export default function Forecast() {
  const { data, loading, error } = useAsync(() => api.forecast(), []);
  const c = chartColors();
  const [split, setSplit] = useState<string>("");

  const parsed = useMemo(() => {
    if (!data?.data) return null;
    const d = data.data as Record<string, any>;
    const splits = new Set<string>();
    const curves: Record<string, { split: string; model: string; leads: { lead: number; nse: number }[] }> = {};
    for (const [k, v] of Object.entries(d)) {
      if (!k.includes("|")) continue;
      const [model, sp] = k.split("|");
      if (!v || typeof v !== "object") continue;
      splits.add(sp);
      const leads = Object.entries(v)
        .filter(([kk]) => kk.startsWith("lead_"))
        .map(([kk, vv]: any) => ({ lead: parseInt(kk.replace("lead_", "")), nse: vv?.pooled_nse }))
        .filter((x) => isFinite(x.nse) && isFinite(x.lead))
        .sort((a, b) => a.lead - b.lead);
      curves[k] = { split: sp, model, leads };
    }
    // baselines
    const base = d["baselines"] || {};
    for (const [sp, v] of Object.entries(base)) {
      splits.add(sp);
      const pers = Object.entries(v as any).filter(([kk]) => kk.includes("persistence"))
        .map(([kk, vv]: any) => ({ lead: parseInt(kk.replace("lead_", "")), nse: vv?.pooled_nse })).filter((x) => isFinite(x.nse));
      const clim = Object.entries(v as any).filter(([kk]) => kk.includes("climatology"))
        .map(([kk, vv]: any) => ({ lead: parseInt(kk.replace("lead_", "")), nse: vv?.pooled_nse })).filter((x) => isFinite(x.nse));
      curves[`persistence|${sp}`] = { split: sp, model: "persistence", leads: pers.sort((a, b) => a.lead - b.lead) };
      curves[`climatology|${sp}`] = { split: sp, model: "climatology", leads: clim.sort((a, b) => a.lead - b.lead) };
    }
    return { splits: Array.from(splits).sort(), curves };
  }, [data]);

  if (loading) return <Spinner label="Loading forecast results…" />;
  if (error) return <ErrorState msg={error} />;
  if (!data?.available || !parsed) return <ErrorState msg="No forecast artifacts found." />;

  const activeSplit = split || parsed.splits[0];
  const active = Object.entries(parsed.curves).filter(([, v]) => v.split === activeSplit);
  const maxLead = Math.max(...active.flatMap(([, v]) => v.leads.map((l) => l.lead)), 4);

  return (
    <div className="fade-in">
      <SectionHeader
        title="Short-term forecasting studio"
        desc="Track C: forecasting with the target well's own history + GRACE + climate. This is a gauged task and is not comparable to ungauged Tracks A/B. Monthly leads ≈ 30/60/90 days; the quarterly CGWB cadence cannot support 14-day horizons."
      >
        <Badge tone="ok">Track C · gauged</Badge>
        <Badge tone="warn">requires target history</Badge>
        <a href="/explanation.md" download="groundwater-explanation.md"
          className="flex items-center gap-1 rounded-md border border-line px-2 py-1 text-[11px] text-muted transition hover:bg-panel2 hover:text-accent">
          <Download className="h-3 w-3" /> What is skill? (.md)
        </a>
      </SectionHeader>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <select value={activeSplit} onChange={(e) => setSplit(e.target.value)}
          className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink">
          {parsed.splits.map((s) => <option key={s} value={s}>{s.replace(/_/g, " ")}</option>)}
        </select>
        <span className="text-[11px] text-muted">test split: {activeSplit.replace(/_/g, " ")}</span>
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        <Panel className="lg:col-span-2">
          <PanelTitle title="Forecast skill vs lead time" sub="pooled NSE on the test period; persistence and climatology are references" />
          <EChart height={320} option={{
            grid: { left: 46, right: 20, top: 30, bottom: 34 },
            tooltip: { trigger: "axis" },
            legend: { top: 0, type: "scroll" },
            xAxis: { type: "category", data: Array.from({ length: maxLead }, (_, i) => `${i + 1}m`), name: "lead" },
            yAxis: { type: "value", name: "NSE", min: -1, max: 1 },
            series: active.map(([k, v], i) => ({
              name: v.model,
              type: "line",
              smooth: true,
              symbolSize: 5,
              lineStyle: { width: k.startsWith("AR3+grace+met") ? 3 : 1.5, color: PALETTE[i % PALETTE.length],
                type: v.model.includes("climatology") ? "dashed" : "solid" },
              itemStyle: { color: PALETTE[i % PALETTE.length] },
              data: Array.from({ length: maxLead }, (_, j) => {
                const f = v.leads.find((l) => l.lead === j + 1);
                return f ? +f.nse.toFixed(3) : null;
              }),
            })),
          }} />
        </Panel>

        <Panel>
          <PanelTitle title="Lead-time table" sub="best model per lead" />
          <table className="w-full text-[12px]">
            <thead><tr className="text-left text-muted"><th className="pb-1">Lead</th><th className="pb-1">≈ days</th><th className="pb-1 text-right">Best NSE</th></tr></thead>
            <tbody>
              {Array.from({ length: maxLead }, (_, i) => i + 1).map((lead) => {
                const best = active
                  .filter(([, v]) => !v.model.includes("climatology"))
                  .map(([k, v]) => ({ k, v, f: v.leads.find((l) => l.lead === lead) }))
                  .filter((x) => x.f)
                  .sort((a, b) => (b.f!.nse ?? -9) - (a.f!.nse ?? -9))[0];
                return (
                  <tr key={lead} className="border-t border-line/60">
                    <td className="py-1.5 text-ink">{lead}m</td>
                    <td className="mono text-muted">~{lead * 30}d</td>
                    <td className="mono text-right text-accent">{best ? `${best.f!.nse.toFixed(3)}` : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-2 text-[10px] leading-snug text-muted">
            Persistence decays sharply; GRACE + soil moisture + rainfall extend skill to ~2 months.
            Beyond 3–4 months the anomaly is not predictable from these forcings.
          </p>
        </Panel>
      </div>

      <Panel className="mt-3">
        <PanelTitle title="Method note" sub="what Track C can and cannot claim" />
        <ul className="space-y-1 text-[12px] text-muted">
          <li>• Horizons are monthly leads (~30/60/90 days); the CGWB quarterly cadence cannot support 14-day groundwater forecasts.</li>
          <li>• Forecasts use the target well's observed history — this is <b className="text-ink">gauged</b> forecasting, not ungauged prediction.</li>
          <li>• Only past information is used at each origin; future rainfall is never assumed.</li>
          <li>• Skill is reported against persistence and climatology on the same test period.</li>
        </ul>
      </Panel>
    </div>
  );
}
