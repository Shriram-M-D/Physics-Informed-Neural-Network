import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { useStore } from "../store";
import { AlertTriangle, Download } from "lucide-react";

export default function Risk() {
  const { data, loading, error } = useAsync(() => api.risk(), []);
  const c = chartColors();
  const { setDistrict, setSection } = useStore();

  if (loading) return <Spinner label="Computing risk ranking…" />;
  if (error) return <ErrorState msg={error} />;
  if (!data) return null;

  const rank = data.ranking;

  return (
    <div className="fade-in">
      <SectionHeader
        title="Groundwater risk & decision intelligence"
        desc="A project-defined composite of decline, depth and monitoring density. These are not official government classifications — they are transparent, reproducible analytical scores."
      >
        <Badge tone="warn"><AlertTriangle className="mr-1 h-3 w-3" />project-defined</Badge>
        <a href="/explanation.md" download="groundwater-explanation.md"
          className="flex items-center gap-1 rounded-md border border-line px-2 py-1 text-[11px] text-muted transition hover:bg-panel2 hover:text-accent">
          <Download className="h-3 w-3" /> Explain these terms (.md)
        </a>
      </SectionHeader>

      <div className="mb-3 rounded-lg border border-warn/30 bg-warn/5 p-2.5 text-[11px] text-warn">
        {data.note}
      </div>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Panel>
          <PanelTitle title="Composite risk score by district" sub="higher = greater concern (decline + depth + sparse monitoring)" />
          <EChart height={360} option={{
            grid: { left: 120, right: 30, top: 12, bottom: 24 },
            tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", name: "risk" },
            yAxis: { type: "category", data: rank.slice(0, 16).map((r) => r.district).reverse(), axisLabel: { fontSize: 10 } },
            series: [{ type: "bar", data: rank.slice(0, 16).map((r) => +r.risk_score.toFixed(2)).reverse(),
              itemStyle: { color: (p: any) => (p.value > 0.6 ? c.danger : p.value > 0 ? c.warn : c.ok), borderRadius: [0, 3, 3, 0] },
              label: { show: true, position: "right", color: c.text, fontSize: 9 } }],
          }} />
        </Panel>

        <Panel>
          <PanelTitle title="Decline vs depth" sub="bubble size = monitoring coverage; colour = risk" />
          <EChart height={360} option={{
            grid: { left: 50, right: 24, top: 20, bottom: 40 },
            tooltip: { formatter: (p: any) => `${p.data[3]}<br/>trend ${p.data[0].toFixed(2)} m/yr · depth ${p.data[1].toFixed(1)} m · n=${p.data[2]}` },
            xAxis: { type: "value", name: "median trend (m/yr)", nameLocation: "middle", nameGap: 26 },
            yAxis: { type: "value", name: "mean depth (m)" },
            visualMap: { show: false, dimension: 4, min: -1, max: 1, inRange: { color: [c.ok, c.warn, c.danger] } },
            series: [{ type: "scatter",
              data: rank.map((r) => [+r.median_sen.toFixed(2), +r.mean_dtw.toFixed(1), r.n_stations, r.district, r.risk_score]),
              symbolSize: (d: any) => 6 + Math.sqrt(d[2]) * 1.4,
              itemStyle: { opacity: 0.8 } }],
          }} />
        </Panel>
      </div>

      <Panel className="mt-3">
        <PanelTitle title="District risk ranking" sub="click a district to explore its time series" />
        <table className="w-full text-[12px]">
          <thead><tr className="text-left text-muted">
            <th className="pb-1">#</th><th className="pb-1">District</th><th className="pb-1 text-right">Risk</th>
            <th className="pb-1 text-right">Median trend</th><th className="pb-1 text-right">Mean depth</th>
            <th className="pb-1 text-right">Stations</th><th className="pb-1 text-right">Declining</th>
          </tr></thead>
          <tbody>
            {rank.map((r, i) => (
              <tr key={r.district} onClick={() => { setDistrict(r.district); setSection("temporal"); }}
                className="cursor-pointer border-t border-line/60 hover:bg-panel2">
                <td className="mono py-1.5 text-muted">{i + 1}</td>
                <td className="text-ink">{r.district}</td>
                <td className="mono text-right">
                  <span className={r.risk_score > 0.6 ? "text-danger" : r.risk_score > 0 ? "text-warn" : "text-ok"}>
                    {fmt.sign(r.risk_score, 2)}
                  </span>
                </td>
                <td className={`mono text-right ${r.median_sen > 0 ? "text-danger" : "text-ok"}`}>{fmt.sign(r.median_sen, 2)}</td>
                <td className="mono text-right text-muted">{fmt.f(r.mean_dtw, 1)} m</td>
                <td className="mono text-right text-muted">{r.n_stations}</td>
                <td className="mono text-right text-muted">{fmt.pct(r.frac_declining, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}
