import { useState } from "react";
import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { useStore } from "../store";

const QUARTERS = ["01", "05", "08", "11"];
const QLABEL: Record<string, string> = { "01": "Jan", "05": "May", "08": "Aug", "11": "Nov" };

export default function Temporal() {
  const { district, setDistrict } = useStore();
  const districts = useAsync(() => api.districts(), []);
  const sel = district ?? districts.data?.districts?.[0]?.district ?? null;
  const dser = useAsync(() => (sel ? api.district(sel) : Promise.resolve(null)), [sel]);
  const c = chartColors();
  const [tab, setTab] = useState<"series" | "yoy" | "seasonal">("series");

  if (districts.loading) return <Spinner label="Loading districts…" />;
  if (districts.error) return <ErrorState msg={districts.error} />;

  const monthly = dser.data?.monthly ?? [];
  const daily = dser.data?.daily_rain ?? [];

  // monthly rainfall from daily
  const rainByMonth = new Map<string, number>();
  for (const d of daily) {
    const key = d.date.slice(0, 7);
    rainByMonth.set(key, (rainByMonth.get(key) ?? 0) + d.rain);
  }

  // year-over-year: quarters x years
  const years = Array.from(new Set(monthly.map((m) => m.month.slice(0, 4)))).sort();
  const yoy = QUARTERS.map((q) => ({
    name: QLABEL[q],
    data: years.map((y) => {
      const row = monthly.find((m) => m.month === `${y}-${q}`);
      return row ? +row.dh.toFixed(2) : null;
    }),
  }));

  // seasonal: mean dh per quarter
  const seasonal = QUARTERS.map((q) => {
    const vals = monthly.filter((m) => m.month.slice(5) === q).map((m) => m.dh);
    const mean = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
    const std = vals.length ? Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length) : 0;
    return { q: QLABEL[q], mean, std, n: vals.length };
  });

  return (
    <div className="fade-in">
      <SectionHeader
        title="Temporal groundwater explorer"
        desc="Quarterly groundwater observations (never interpolated to daily) shown alongside daily gauge rainfall, year-over-year and seasonal structure."
      >
        <select value={sel ?? ""} onChange={(e) => setDistrict(e.target.value)}
          className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink">
          {districts.data?.districts.map((d) => <option key={d.district} value={d.district}>{d.district}</option>)}
        </select>
      </SectionHeader>

      {dser.data && (
        <div className="mb-3 grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Mini label="Stations" value={fmt.n(dser.data.district.n_stations)} />
          <Mini label="Mean depth" value={`${fmt.f(dser.data.district.mean_dtw, 1)} m`} />
          <Mini label="Median trend" value={`${fmt.sign(dser.data.district.median_sen, 2)} m/yr`}
            tone={dser.data.district.median_sen > 0 ? "warn" : "ok"} />
          <Mini label="Declining stations" value={fmt.pct(dser.data.district.frac_declining, 0)} />
        </div>
      )}

      <div className="panel mb-3 flex w-fit p-1">
        {(["series", "yoy", "seasonal"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)}
            className={`rounded-md px-3 py-1 text-xs capitalize ${tab === t ? "bg-accent/15 text-accent" : "text-muted"}`}>
            {t === "series" ? "Time series" : t === "yoy" ? "Year over year" : "Seasonal"}
          </button>
        ))}
      </div>

      {dser.loading && <Spinner />}
      {dser.data && (
        <div className="grid grid-cols-1 gap-3">
          {tab === "series" && (
            <>
              <Panel>
                <PanelTitle title={`${sel}: quarterly groundwater anomaly & rainfall`}
                  sub="bars = quarterly mean 3-month rainfall (mm); line = mean dh anomaly (m)" />
                <EChart height={300} option={{
                  grid: { left: 44, right: 46, top: 30, bottom: 30 },
                  tooltip: { trigger: "axis" },
                  legend: { top: 0 },
                  xAxis: { type: "category", data: monthly.map((m) => m.month) },
                  yAxis: [{ type: "value", name: "Δh (m)" }, { type: "value", name: "rain (mm)" }],
                  series: [
                    { name: "Anomaly (m)", type: "line", data: monthly.map((m) => +m.dh.toFixed(2)),
                      smooth: true, symbolSize: 4, lineStyle: { color: c.accent, width: 2 }, itemStyle: { color: c.accent },
                      markLine: { silent: true, symbol: "none", lineStyle: { color: c.muted, type: "dashed", width: 1 },
                        data: [{ yAxis: 0 }] } },
                    { name: "Rainfall (mm)", type: "bar", yAxisIndex: 1,
                      data: monthly.map((m) => +(rainByMonth.get(m.month) ?? 0).toFixed(0)),
                      itemStyle: { color: "rgba(96,165,250,0.4)" } },
                  ],
                }} />
              </Panel>
              <Panel>
                <PanelTitle title={`${sel}: daily gauge rainfall (2013–2022)`}
                  sub={`${daily.length} daily district totals from the gauge network — the same series is not used to synthesise groundwater.`} />
                <EChart height={200} option={{
                  grid: { left: 44, right: 16, top: 16, bottom: 26 },
                  tooltip: { trigger: "axis" },
                  xAxis: { type: "category", data: daily.map((d) => d.date), axisLabel: { fontSize: 9, interval: 700 } },
                  yAxis: { type: "value", name: "mm/day" },
                  dataZoom: [{ type: "inside" }, { type: "slider", height: 14, bottom: 2 }],
                  series: [{ type: "line", data: daily.map((d) => +d.rain.toFixed(1)), showSymbol: false,
                    sampling: "lttb", lineStyle: { color: "#60a5fa", width: 1 }, areaStyle: { color: "rgba(96,165,250,0.18)" } }],
                }} />
              </Panel>
            </>
          )}

          {tab === "yoy" && (
            <Panel>
              <PanelTitle title={`${sel}: anomaly by quarter and year`} sub="grouped bars — compare the same season across years" />
              <EChart height={340} option={{
                grid: { left: 44, right: 20, top: 30, bottom: 40 },
                tooltip: { trigger: "axis" },
                legend: { top: 0 },
                xAxis: { type: "category", data: years },
                yAxis: { type: "value", name: "Δh (m)" },
                series: yoy.map((s) => ({ name: s.name, type: "bar", data: s.data, barGap: "10%" })),
              }} />
            </Panel>
          )}

          {tab === "seasonal" && (
            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              <Panel>
                <PanelTitle title={`${sel}: seasonal anomaly profile`} sub="mean ± std of dh by observation quarter" />
                <EChart height={300} option={{
                  grid: { left: 44, right: 20, top: 20, bottom: 30 },
                  tooltip: { trigger: "axis" },
                  xAxis: { type: "category", data: seasonal.map((s) => s.q) },
                  yAxis: { type: "value", name: "Δh (m)" },
                  series: [
                    { type: "bar", data: seasonal.map((s) => +s.mean.toFixed(2)),
                      itemStyle: { color: (p: any) => (p.value >= 0 ? c.danger : c.accent2), borderRadius: [3, 3, 0, 0] },
                      errorBar: undefined },
                  ],
                }} />
              </Panel>
              <Panel>
                <PanelTitle title="Quarterly statistics" sub="mean anomaly and variability" />
                <table className="w-full text-[12px]">
                  <thead><tr className="text-left text-muted">
                    <th className="pb-1">Quarter</th><th className="pb-1">Mean Δh</th><th className="pb-1">σ</th><th className="pb-1">n</th>
                  </tr></thead>
                  <tbody>
                    {seasonal.map((s) => (
                      <tr key={s.q} className="border-t border-line/60">
                        <td className="py-1.5 text-ink">{s.q}</td>
                        <td className={`mono ${s.mean >= 0 ? "text-danger" : "text-accent"}`}>{fmt.sign(s.mean, 2)} m</td>
                        <td className="mono text-muted">{fmt.f(s.std, 2)}</td>
                        <td className="mono text-muted">{s.n}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Panel>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function Mini({ label, value, tone = "default" }: { label: string; value: string; tone?: "default" | "ok" | "warn" }) {
  const cls = tone === "warn" ? "text-warn" : tone === "ok" ? "text-ok" : "text-ink";
  return (
    <div className="panel p-3">
      <div className="text-[10px] uppercase tracking-wide text-muted">{label}</div>
      <div className={`mono mt-1 text-lg font-semibold ${cls}`}>{value}</div>
    </div>
  );
}
