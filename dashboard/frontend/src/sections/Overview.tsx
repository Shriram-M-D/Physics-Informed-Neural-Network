import { useAsync } from "../lib/useAsync";
import { api } from "../lib/api";
import { Panel, PanelTitle, StatCard, SectionHeader, Spinner, ErrorState, Badge } from "../components/ui";
import EChart from "../components/EChart";
import { chartColors } from "../lib/chartTheme";
import { fmt } from "../lib/format";
import { Droplets, Gauge, TrendingDown, MapPin, Radar, Sparkles } from "lucide-react";
import { useStore } from "../store";

export default function Overview() {
  const { data, error, loading } = useAsync(() => api.overview(), []);
  const insights = useAsync(() => api.insights(), []);
  const c = chartColors();
  const setSection = useStore((s) => s.setSection);

  if (loading) return <Spinner label="Loading overview…" />;
  if (error) return <ErrorState msg={error} />;
  if (!data) return null;

  const yearly = data.yearly_dh;
  const depthHist = data.depth.hist;

  return (
    <div className="fade-in">
      <SectionHeader
        title="Executive overview"
        desc="Karnataka groundwater state from the quarterly CGWB panel (2013–2022). Every figure is computed from the project's real data — no synthetic values."
      >
        <Badge tone="accent">Panel · {data.date_range[0]} → {data.date_range[1]}</Badge>
        <Badge>Quarterly observations</Badge>
      </SectionHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Monitoring stations" value={fmt.n(data.n_stations)} unit="wells"
          hint={`${fmt.n(data.split_counts.test ?? 0)} spatially held-out`} icon={<MapPin className="h-4 w-4" />} />
        <StatCard label="Observations" value={fmt.n(data.n_obs)} unit="records"
          hint="quarterly depth-to-water" icon={<Droplets className="h-4 w-4" />} tone="accent" />
        <StatCard label="Median depth" value={fmt.f(data.depth.median, 1)} unit="m bgl"
          hint={`p10 ${fmt.f(data.depth.p10, 1)} · p90 ${fmt.f(data.depth.p90, 1)}`}
          icon={<Gauge className="h-4 w-4" />} />
        <StatCard label="Stations declining" value={fmt.pct(data.trend.frac_declining, 0)}
          hint={`mean trend ${fmt.sign(data.trend.mean_sen_slope_m_per_yr, 2)} m/yr`}
          tone={data.trend.frac_declining > 0.5 ? "warn" : "ok"} icon={<TrendingDown className="h-4 w-4" />} />
      </div>

      <div className="mt-3 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Best ungauged NSE" value={fmt.f(data.model.best_ungauged_nse, 3)}
          hint="Track A · 251 held-out wells" tone="accent" icon={<Radar className="h-4 w-4" />} />
        <StatCard label="Best semi-gauged NSE" value={fmt.f(data.model.best_semigauged_nse, 3)}
          hint="Track B · in-region 20 km" icon={<Radar className="h-4 w-4" />} />
        <StatCard label="Mean anomaly" value={fmt.sign(data.anomaly.mean, 2)} unit="m"
          hint={`σ ${fmt.f(data.anomaly.std, 2)} m vs 2013–19`} />
        <StatCard label="Declining share" value={fmt.pct(1 - data.anomaly.frac_negative, 0)}
          hint="records deeper than 2013–19 baseline" tone="warn" />
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-3">
        <Panel className="lg:col-span-2">
          <PanelTitle title="Statewide groundwater anomaly vs rainfall" sub="annual mean anomaly (m) and annual mean gauge rainfall (mm/month)" />
          <EChart height={250} option={{
            grid: { left: 44, right: 46, top: 28, bottom: 30 },
            tooltip: { trigger: "axis" },
            legend: { top: 0 },
            xAxis: { type: "category", data: yearly.map((y) => y.year) },
            yAxis: [
              { type: "value", name: "Δh (m)", nameTextStyle: { color: c.muted, fontSize: 10 } },
              { type: "value", name: "rain", nameTextStyle: { color: c.muted, fontSize: 10 } },
            ],
            series: [
              { name: "Anomaly (m)", type: "bar", data: yearly.map((y) => +y.dh.toFixed(2)),
                itemStyle: { color: (p: any) => (p.value >= 0 ? c.danger : c.accent2), borderRadius: [2, 2, 0, 0] } },
              { name: "Rainfall", type: "line", yAxisIndex: 1, smooth: true,
                data: data.yearly_rain.map((y) => +y.rain.toFixed(0)),
                lineStyle: { color: c.accent, width: 2 }, itemStyle: { color: c.accent }, symbolSize: 5 },
            ],
          }} />
        </Panel>

        <Panel>
          <PanelTitle title="Depth distribution" sub="depth to water (m bgl), all observations" />
          <EChart height={250} option={{
            grid: { left: 40, right: 16, top: 16, bottom: 30 },
            tooltip: {},
            xAxis: { type: "category", data: depthHist.map((h) => h.bin.toFixed(0)) },
            yAxis: { type: "value" },
            series: [{ type: "bar", data: depthHist.map((h) => h.count),
              itemStyle: { color: c.accent2, borderRadius: [2, 2, 0, 0] } }],
          }} />
        </Panel>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Panel>
          <PanelTitle title="Automated insights" sub="statistically derived — each links to its evidence"
            right={<Badge tone="accent"><Sparkles className="mr-1 h-3 w-3" />{insights.data?.insights.length ?? 0}</Badge>} />
          <div className="space-y-2">
            {insights.loading && <Spinner />}
            {insights.data?.insights.slice(0, 7).map((it, i) => (
              <button key={i} onClick={() => setSection(linkToSection(it.link))}
                className="w-full rounded-lg border border-line bg-panel2 p-2.5 text-left transition hover:border-accent/40">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-ink">{it.title}</span>
                  <Badge tone={it.kind.includes("declin") ? "danger" : it.kind.includes("gap") ? "warn" : "accent"}>{it.region}</Badge>
                </div>
                <p className="mt-1 text-[11px] leading-snug text-muted">{it.evidence}</p>
                <p className="mt-0.5 text-[10px] text-muted/70">{it.confidence}</p>
              </button>
            ))}
          </div>
        </Panel>

        <Panel>
          <PanelTitle title="Data coverage & quality" sub="monitoring density and panel composition" />
          <div className="space-y-2.5 text-[12px]">
            <Row label="Train / val / test stations"
              value={`${data.split_counts.train} / ${data.split_counts.val} / ${data.split_counts.test}`} />
            <Row label="Median stations per district" value={fmt.f(data.coverage.stations_per_district_median, 0)} />
            <Row label="Sparsest districts" value={data.coverage.monitoring_gap_districts.join(", ")} />
            <Row label="Groundwater cadence" value="Quarterly (Jan/May/Aug/Nov)" />
            <Row label="Rainfall cadence" value="Daily gauges → district-day (2001–2025)" />
            <Row label="Target" value="dh_m = depth − station 2013–19 baseline" />
            <Row label="Held-out protocol" value="Spatial block, 251 wells never seen in training" />
          </div>
          <div className="mt-3 rounded-lg border border-line bg-panel2 p-2.5 text-[11px] leading-snug text-muted">
            <b className="text-ink">Honest note.</b> Groundwater is observed quarterly; the app never
            interpolates it to daily. Daily rainfall is shown separately. Spatial interpolation on the
            map is not presented as observation.
          </div>
        </Panel>
      </div>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-line/60 pb-1.5">
      <span className="text-muted">{label}</span>
      <span className="mono text-right text-ink">{value}</span>
    </div>
  );
}

function linkToSection(link: string) {
  if (link.startsWith("/district")) return "temporal" as const;
  if (link.includes("hydro")) return "hydro" as const;
  if (link.includes("rain")) return "rainfall" as const;
  return "overview" as const;
}
