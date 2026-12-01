import { useState } from "react";
import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { SectionHeader, Badge, Panel, PanelTitle, Spinner } from "../components/ui";
import KarnatakaMap from "../components/KarnatakaMap";
import Scene3D from "../components/Scene3D";
import EChart from "../components/EChart";
import { useStore } from "../store";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { Map as MapIcon, Box, X } from "lucide-react";

export default function Map3D() {
  const [mode, setMode] = useState<"map" | "3d">("map");
  const { district, setDistrict, aquifer, setAquifer, stationId, setStation } = useStore();
  const districts = useAsync(() => api.districts(), []);
  const hydro = useAsync(() => api.hydro(), []);
  const station = useAsync(() => (stationId ? api.station(stationId) : Promise.resolve(null)), [stationId]);
  const c = chartColors();

  return (
    <div className="fade-in">
      <SectionHeader
        title="Spatial groundwater intelligence"
        desc="Explore the quarterly panel across Karnataka. Colour by depth, anomaly, trend or aquifer; drag the timeline; click a station for its history."
      >
        <div className="panel flex p-1">
          <button onClick={() => setMode("map")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 text-xs ${mode === "map" ? "bg-accent/15 text-accent" : "text-muted"}`}>
            <MapIcon className="h-3.5 w-3.5" /> Map
          </button>
          <button onClick={() => setMode("3d")}
            className={`flex items-center gap-1.5 rounded-md px-3 py-1 text-xs ${mode === "3d" ? "bg-accent/15 text-accent" : "text-muted"}`}>
            <Box className="h-3.5 w-3.5" /> 3D
          </button>
        </div>
      </SectionHeader>

      <div className="mb-3 flex flex-wrap items-center gap-2">
        <select value={district ?? ""} onChange={(e) => setDistrict(e.target.value || null)}
          className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink">
          <option value="">All districts</option>
          {districts.data?.districts.map((d) => <option key={d.district} value={d.district}>{d.district}</option>)}
        </select>
        <select value={aquifer ?? ""} onChange={(e) => setAquifer(e.target.value || null)}
          className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink">
          <option value="">All aquifers</option>
          {hydro.data?.aquifers.map((a) => <option key={a.aquifer} value={a.aquifer}>{a.aquifer}</option>)}
        </select>
        {(district || aquifer) && (
          <button onClick={() => { setDistrict(null); setAquifer(null); }}
            className="flex items-center gap-1 rounded-lg border border-line px-2 py-1.5 text-[11px] text-muted hover:text-ink">
            <X className="h-3 w-3" /> reset
          </button>
        )}
        <Badge>{district ?? "Karnataka"}{aquifer ? ` · ${aquifer}` : ""}</Badge>
      </div>

      <div className="grid grid-cols-1 gap-3 xl:grid-cols-4">
        <div className="xl:col-span-3" style={{ height: "68vh", minHeight: 480 }}>
          {mode === "map" ? <KarnatakaMap /> : <Scene3D />}
        </div>

        <Panel className="xl:col-span-1">
          {!stationId && (
            <div className="flex h-full flex-col items-center justify-center text-center text-muted">
              <MapIcon className="mb-2 h-6 w-6 opacity-40" />
              <p className="text-xs">Click a station on the {mode === "map" ? "map" : "3D field"} to inspect its quarterly history.</p>
            </div>
          )}
          {stationId && (
            <div>
              <div className="mb-2 flex items-start justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-ink">{station.data?.station.name ?? stationId}</h3>
                  <p className="text-[11px] text-muted">{station.data?.station.district} · {station.data?.station.aquifer}</p>
                </div>
                <button onClick={() => setStation(null)} className="text-muted hover:text-ink"><X className="h-4 w-4" /></button>
              </div>
              {station.loading && <Spinner />}
              {station.data && (
                <>
                  <div className="mb-2 grid grid-cols-2 gap-2 text-[11px]">
                    <KV k="Mean depth" v={`${fmt.f(station.data.station.mean_dtw, 1)} m`} />
                    <KV k="Trend" v={`${fmt.sign(station.data.station.sen_slope, 2)} m/yr`} />
                    <KV k="Observations" v={fmt.n(station.data.station.n_obs)} />
                    <KV k="Split" v={station.data.station.split} />
                  </div>
                  <EChart height={180} option={seriesOption(station.data.series, c)} />
                  <p className="mt-1 text-[10px] text-muted">Quarterly depth (m bgl) and 3-month rainfall (mm).</p>
                </>
              )}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}

function KV({ k, v }: { k: string; v: string }) {
  return <div className="rounded-md bg-panel2 px-2 py-1"><div className="text-[9px] uppercase tracking-wide text-muted">{k}</div><div className="mono text-ink">{v}</div></div>;
}

function seriesOption(series: any[], c: any) {
  return {
    grid: { left: 34, right: 30, top: 12, bottom: 22 },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: series.map((s) => s.month.slice(2)), axisLabel: { fontSize: 8, interval: 8 } },
    yAxis: [{ type: "value", name: "m", nameTextStyle: { fontSize: 9, color: c.muted } },
      { type: "value", name: "mm", nameTextStyle: { fontSize: 9, color: c.muted } }],
    series: [
      { name: "depth", type: "line", data: series.map((s) => s.dtw), smooth: true, symbolSize: 3,
        lineStyle: { color: c.accent2, width: 2 }, itemStyle: { color: c.accent2 } },
      { name: "rain3m", type: "bar", yAxisIndex: 1, data: series.map((s) => s.rain3m),
        itemStyle: { color: "rgba(96,165,250,0.35)" } },
    ],
  };
}
