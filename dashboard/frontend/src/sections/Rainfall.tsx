import { useState } from "react";
import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";

export default function Rainfall() {
  const [group, setGroup] = useState<"district" | "aquifer">("district");
  const districts = useAsync(() => api.districts(), []);
  const hydro = useAsync(() => api.hydro(), []);
  const [name, setName] = useState<string>("");
  const lag = useAsync(() => api.lag(group, name || undefined), [group, name]);
  const c = chartColors();

  const options = group === "district"
    ? districts.data?.districts.map((d) => d.district) ?? []
    : hydro.data?.aquifers.map((a) => a.aquifer) ?? [];

  const peak = [...(lag.data?.district_peak ?? [])].sort((a, b) => Math.abs(b.corr) - Math.abs(a.corr));

  return (
    <div className="fade-in">
      <SectionHeader
        title="Rainfall ↔ groundwater relationship"
        desc="Lagged correlations between rainfall / soil moisture and groundwater anomaly. These are associations on the quarterly panel — correlation is not causation."
      >
        <Badge tone="warn">correlation ≠ causation</Badge>
      </SectionHeader>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <div className="panel flex p-1">
          {(["district", "aquifer"] as const).map((g) => (
            <button key={g} onClick={() => { setGroup(g); setName(""); }}
              className={`rounded-md px-3 py-1 text-xs capitalize ${group === g ? "bg-accent/15 text-accent" : "text-muted"}`}>{g}</button>
          ))}
        </div>
        <select value={name} onChange={(e) => setName(e.target.value)}
          className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink">
          <option value="">Statewide</option>
          {options.map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      </div>

      {lag.loading && <Spinner />}
      {lag.error && <ErrorState msg={lag.error} />}
      {lag.data && (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <Panel>
            <PanelTitle title="Lag correlation curve" sub={`${name || "Statewide"} — dh(t) vs rainfall(t−k)`} />
            <EChart height={300} option={{
              grid: { left: 44, right: 20, top: 30, bottom: 30 },
              tooltip: { trigger: "axis" },
              legend: { top: 0 },
              xAxis: { type: "category", data: lag.data.lag_curve.map((l) => `${l.lag_months}m`) },
              yAxis: { type: "value", name: "r", min: -1, max: 1 },
              series: [
                { name: "3-month rain", type: "line", smooth: true, symbolSize: 6,
                  data: lag.data.lag_curve.map((l) => l.corr_rain3m == null ? null : +l.corr_rain3m.toFixed(3)),
                  lineStyle: { color: c.accent2, width: 2 }, itemStyle: { color: c.accent2 } },
                { name: "Soil moisture", type: "line", smooth: true, symbolSize: 6,
                  data: lag.data.lag_curve.map((l) => l.corr_soilmoisture == null ? null : +l.corr_soilmoisture.toFixed(3)),
                  lineStyle: { color: c.ok, width: 2 }, itemStyle: { color: c.ok } },
              ],
            }} />
            <p className="mt-1 text-[10px] text-muted">{lag.data.note}</p>
          </Panel>

          <Panel>
            <PanelTitle title="Strongest rain–groundwater coupling by district" sub="peak |r| and the lag at which it occurs" />
            <EChart height={300} option={{
              grid: { left: 120, right: 30, top: 12, bottom: 24 },
              tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
              xAxis: { type: "value", name: "peak |r|", min: 0, max: 1 },
              yAxis: { type: "category", data: peak.slice(0, 12).map((p) => p.district).reverse(), axisLabel: { fontSize: 10 } },
              series: [{ type: "bar", data: peak.slice(0, 12).map((p) => +Math.abs(p.corr).toFixed(3)).reverse(),
                itemStyle: { color: c.accent, borderRadius: [0, 3, 3, 0] },
                label: { show: true, position: "right", color: c.text, fontSize: 9,
                  formatter: (p: any) => `${p.value} (${peak.slice(0, 12).reverse()[p.dataIndex].lag}m)` } }],
            }} />
          </Panel>

          <Panel className="lg:col-span-2">
            <PanelTitle title="District lag table" sub="all districts, sorted by coupling strength" />
            <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-[12px] md:grid-cols-3 lg:grid-cols-4">
              {peak.map((p) => (
                <div key={p.district} className="flex items-center justify-between border-b border-line/50 py-1">
                  <span className="text-ink">{p.district}</span>
                  <span className="mono text-muted">{p.corr.toFixed(2)} · {p.lag}m</span>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}
