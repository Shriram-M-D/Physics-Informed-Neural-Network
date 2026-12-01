import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner, ErrorState } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { useStore } from "../store";
import { aquiferColor } from "../lib/colors";

export default function Hydro() {
  const { data, loading, error } = useAsync(() => api.hydro(), []);
  const { aquifer, setAquifer, setSection } = useStore();
  const c = chartColors();

  if (loading) return <Spinner label="Loading hydrogeology…" />;
  if (error) return <ErrorState msg={error} />;
  if (!data) return null;

  const aq = data.aquifers;
  const top = data.aquifer_district;

  return (
    <div className="fade-in">
      <SectionHeader
        title="Hydrogeological intelligence"
        desc="How groundwater depth and trends differ across major principal aquifers (CGWB) and their geological ages. Geology is a static control, not a temporal driver."
      >
        <Badge tone="accent">{aq.length} aquifer classes</Badge>
      </SectionHeader>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Panel>
          <PanelTitle title="Mean depth by aquifer" sub="depth to water (m bgl), averaged over stations" />
          <EChart height={300} option={{
            grid: { left: 130, right: 30, top: 12, bottom: 24 },
            tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", name: "m" },
            yAxis: { type: "category", data: aq.map((a) => a.aquifer).reverse(), axisLabel: { fontSize: 10 } },
            series: [{ type: "bar", data: aq.map((a) => +a.mean_dtw.toFixed(2)).reverse(),
              itemStyle: { color: (p: any) => aquiferColor(aq.slice().reverse()[p.dataIndex].aquifer), borderRadius: [0, 3, 3, 0] },
              label: { show: true, position: "right", color: c.text, fontSize: 9, formatter: "{c}" } }],
          }} />
        </Panel>

        <Panel>
          <PanelTitle title="Mean trend by aquifer" sub="Sen slope of annual depth (m/yr); positive = deepening" />
          <EChart height={300} option={{
            grid: { left: 130, right: 30, top: 12, bottom: 24 },
            tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", name: "m/yr" },
            yAxis: { type: "category", data: aq.map((a) => a.aquifer).reverse(), axisLabel: { fontSize: 10 } },
            series: [{ type: "bar", data: aq.map((a) => +a.mean_sen.toFixed(3)).reverse(),
              itemStyle: { color: (p: any) => (p.value > 0 ? c.danger : c.ok), borderRadius: [0, 3, 3, 0] },
              label: { show: true, position: "right", color: c.text, fontSize: 9 } }],
          }} />
        </Panel>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-3">
        <Panel>
          <PanelTitle title="By geological age" sub="stations and mean depth" />
          <div className="space-y-2">
            {data.ages.map((a) => (
              <div key={a.aquifer_age} className="flex items-center justify-between gap-2 rounded-lg bg-panel2 px-2.5 py-2 text-[12px]">
                <span className="text-ink">{a.aquifer_age}</span>
                <span className="mono text-muted">{fmt.n(a.n)} st · {fmt.f(a.mean_dtw, 1)} m · {fmt.sign(a.mean_sen, 2)} m/yr</span>
              </div>
            ))}
          </div>
        </Panel>

        <Panel className="lg:col-span-2">
          <PanelTitle title="Aquifer × district coverage" sub="where each aquifer is monitored (top 40 cells)" />
          <EChart height={280} option={{
            grid: { left: 120, right: 20, top: 12, bottom: 60 },
            tooltip: { position: "top" },
            xAxis: { type: "category", data: Array.from(new Set(top.map((t) => t.district))), axisLabel: { rotate: 40, fontSize: 9 } },
            yAxis: { type: "category", data: Array.from(new Set(top.map((t) => t.aquifer))), axisLabel: { fontSize: 9 } },
            visualMap: { min: 0, max: Math.max(...top.map((t) => t.n)), calculable: true, orient: "horizontal", left: "center", bottom: 0,
              inRange: { color: ["#0e1621", "#0d9488", "#2dd4bf"] }, textStyle: { color: c.muted, fontSize: 9 } },
            series: [{ type: "heatmap", data: top.map((t) => [t.district, t.aquifer, t.n]),
              label: { show: false }, emphasis: { itemStyle: { borderColor: "#fff", borderWidth: 1 } } }],
          }} />
        </Panel>
      </div>

      <Panel className="mt-3">
        <PanelTitle title="Aquifer class table" sub="click a row to filter the map" />
        <table className="w-full text-[12px]">
          <thead><tr className="text-left text-muted">
            <th className="pb-1">Aquifer</th><th className="pb-1 text-right">Stations</th>
            <th className="pb-1 text-right">Mean depth</th><th className="pb-1 text-right">Mean trend</th>
            <th className="pb-1 text-right">Trend σ</th><th className="pb-1 text-right">Mean elev</th>
          </tr></thead>
          <tbody>
            {aq.map((a) => (
              <tr key={a.aquifer} onClick={() => { setAquifer(a.aquifer); setSection("map3d"); }}
                className={`cursor-pointer border-t border-line/60 hover:bg-panel2 ${aquifer === a.aquifer ? "bg-accent/5" : ""}`}>
                <td className="py-1.5"><span className="inline-flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: aquiferColor(a.aquifer) }} />{a.aquifer}</span></td>
                <td className="mono text-right">{fmt.n(a.n_stations)}</td>
                <td className="mono text-right">{fmt.f(a.mean_dtw, 1)} m</td>
                <td className={`mono text-right ${a.mean_sen > 0 ? "text-danger" : "text-ok"}`}>{fmt.sign(a.mean_sen, 2)}</td>
                <td className="mono text-right text-muted">{fmt.f(a.std_sen, 2)}</td>
                <td className="mono text-right text-muted">{fmt.f(a.mean_elev, 0)} m</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </div>
  );
}
