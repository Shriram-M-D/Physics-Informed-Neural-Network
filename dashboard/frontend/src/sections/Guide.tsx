import { Section, useStore } from "../store";
import type { ReactNode } from "react";
import { SectionHeader, Badge, Panel, PanelTitle } from "../components/ui";
import {
  BookOpen, LayoutDashboard, Globe2, LineChart, Layers, CloudRain,
  BrainCircuit, CalendarClock, ShieldAlert, ArrowRight, MousePointerClick,
  SlidersHorizontal, SunMoon, Play, Database, Target, Gauge, Info,
  AlertTriangle, CheckCircle2, Droplets, MapPin, TrendingDown,
} from "lucide-react";

type GuidePage = {
  id: Section;
  label: string;
  hint: string;
  icon: any;
  tone: "accent" | "warn" | "ok";
  what: string;
  tryThis: string[];
  caveat: string;
};

const PAGES: GuidePage[] = [
  {
    id: "overview",
    label: "Overview",
    hint: "Executive summary",
    icon: LayoutDashboard,
    tone: "accent",
    what:
      "The one-screen summary of the whole dataset: how many wells, how deep the water is, how many wells are declining, the statewide anomaly versus rainfall, and automatically generated insights.",
    tryThis: [
      "Read the four KPI rows at the top — they answer “what is the state of groundwater?”",
      "Hover the anomaly-vs-rainfall chart to compare a year's rainfall with the water-table change.",
      "Click any insight card to jump to the page that contains its evidence.",
    ],
    caveat:
      "The “declining share” means records deeper than each well's 2013–19 baseline, not an official classification.",
  },
  {
    id: "map3d",
    label: "Spatial",
    hint: "Map & 3D field",
    icon: Globe2,
    tone: "accent",
    what:
      "An interactive map of all 1,542 wells. Each dot is a well, coloured by depth, anomaly, trend or aquifer. You can scrub through time and inspect a single well.",
    tryThis: [
      "Use the colour buttons (depth / anomaly / trend / aquifer) to change what the dots mean.",
      "Drag the timeline at the bottom, or press play, to animate the quarters.",
      "Click any well to open its quarterly history on the right.",
      "Switch to 3D to see bar height as depth to water; drag to orbit.",
    ],
    caveat:
      "Dots show real quarterly observations. The map does not interpolate groundwater between wells or between quarters.",
  },
  {
    id: "temporal",
    label: "Temporal",
    hint: "Time explorer",
    icon: LineChart,
    tone: "accent",
    what:
      "Pick one district and study how its groundwater changed over time, compared with the daily rainfall measured in that district.",
    tryThis: [
      "Choose a district from the dropdown at the top right.",
      "Use the three tabs: Time series (trend), Year over year (same season across years), Seasonal (which quarter is lowest).",
      "Read the four mini-stats for station count, mean depth, trend and share declining.",
    ],
    caveat:
      "Groundwater is observed only in Jan / May / Aug / Nov. The line connects those quarters; it is not daily groundwater.",
  },
  {
    id: "hydro",
    label: "Hydrogeology",
    hint: "Aquifers & geology",
    icon: Layers,
    tone: "warn",
    what:
      "How groundwater behaves in different rock types (aquifers) and geological ages — for example Basalt versus Banded Gneissic Complex.",
    tryThis: [
      "Compare mean depth and mean trend across aquifers in the two bar charts.",
      "Look at the aquifer × district heatmap to see where each rock type is monitored.",
      "Click a row in the table to filter the Spatial map to that aquifer.",
    ],
    caveat:
      "Geology is a static control. It explains where water is stored, not why it changed this quarter.",
  },
  {
    id: "rainfall",
    label: "Rainfall",
    hint: "Rain–GW coupling",
    icon: CloudRain,
    tone: "warn",
    what:
      "How strongly rainfall and soil moisture are associated with groundwater, and after how many months the relationship is strongest.",
    tryThis: [
      "Switch between district and aquifer grouping.",
      "Read the lag curve: the peak tells you the delay between rain and water-table response.",
      "Use the district table to find places with strong versus weak coupling.",
    ],
    caveat:
      "These are correlations, not proof that rain causes the change. Other factors (pumping, geology) also matter.",
  },
  {
    id: "models",
    label: "Models",
    hint: "AI intelligence",
    icon: BrainCircuit,
    tone: "ok",
    what:
      "Every model we trained, scored on the same 251 wells that were never used in training. It shows how well we can predict an unmonitored well.",
    tryThis: [
      "Start on the Leaderboard: Track A is fully ungauged, Track B uses nearby monitored wells, Track C is forecasting.",
      "Open Predictions & errors and pick a model to see predicted vs observed, residuals, and per-well skill.",
      "Open Ablation to see why adding rainfall/geology did not help.",
      "Open Significance to see whether an improvement is real or just noise.",
    ],
    caveat:
      "Never compare Track B or C numbers directly with Track A — they use extra information (neighbours or the well's own history).",
  },
  {
    id: "forecast",
    label: "Forecast",
    hint: "Track C",
    icon: CalendarClock,
    tone: "ok",
    what:
      "Short-term forecasting: given a well's own past measurements plus GRACE and climate, how far ahead can we predict?",
    tryThis: [
      "Choose a train/test split from the dropdown.",
      "Read the skill-vs-lead chart: skill drops quickly after 1–2 months.",
      "Use the lead-time table for the best score at each horizon.",
    ],
    caveat:
      "This is a gauged task — it needs the well's own history. It is not the ungauged problem in Track A.",
  },
  {
    id: "risk",
    label: "Risk",
    hint: "Decision support",
    icon: ShieldAlert,
    tone: "warn",
    what:
      "A ranked list of districts by a transparent composite score combining decline, depth and how sparse the monitoring network is.",
    tryThis: [
      "Read the ranked table from most to least concern.",
      "Hover the bubble chart: x = trend, y = depth, size = number of stations.",
      "Click a district to open its time series.",
    ],
    caveat:
      "The score is project-defined, not an official government risk category. The formula is shown on the page.",
  },
];

const GLOSSARY: { term: string; meaning: string }[] = [
  { term: "dh_m", meaning: "Groundwater anomaly: current depth minus that well's own 2013–2019 baseline. Positive = water table deeper than usual." },
  { term: "m bgl", meaning: "Metres below ground level — how far down the water surface is." },
  { term: "NSE", meaning: "Nash–Sutcliffe efficiency. 1 = perfect, 0 = only as good as predicting the average, below 0 = worse than the average." },
  { term: "Per-well NSE", meaning: "Compute NSE inside each well, then take the median. Stops a few large wells from dominating the score." },
  { term: "Track A", meaning: "Fully ungauged: the target well is never observed — the hardest, honest setting." },
  { term: "Track B", meaning: "Semi-gauged: same-month observations from monitored neighbouring wells are allowed." },
  { term: "Track C", meaning: "Forecasting: the well's own past observations are required. Gauged, not comparable to A/B." },
  { term: "Sen slope", meaning: "A robust trend in metres per year. Positive = getting deeper (declining)." },
  { term: "GRACE", meaning: "Satellite gravity mission used as a large-scale groundwater storage proxy." },
  { term: "Quarterly panel", meaning: "Groundwater is measured in Jan, May, Aug and Nov only — not monthly or daily." },
];

const CONTROLS = [
  { icon: BookOpen, title: "Left sidebar", text: "Switch between pages. This Guide is always first." },
  { icon: SunMoon, title: "Theme toggle", text: "Top-right button switches dark and light themes." },
  { icon: SlidersHorizontal, title: "Filters", text: "On Spatial you can filter by district and aquifer." },
  { icon: Play, title: "Timeline", text: "On Spatial, drag or play to move through quarters." },
  { icon: MousePointerClick, title: "Clickable rows", text: "Tables in Hydrogeology, Risk and Temporal jump to related views." },
  { icon: Target, title: "Model selector", text: "In Models → Predictions, change which model's errors you see." },
];

function GuideCard({ p }: { p: GuidePage }) {
  const setSection = useStore((s) => s.setSection);
  const Icon = p.icon;
  return (
    <div className="panel flex flex-col p-4">
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent">
          <Icon className="h-[18px] w-[18px]" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h3 className="text-[13px] font-semibold text-ink">{p.label}</h3>
            <Badge tone={p.tone}>{p.hint}</Badge>
          </div>
          <p className="mt-1.5 text-[12px] leading-relaxed text-muted">{p.what}</p>
        </div>
      </div>

      <div className="mt-3 rounded-lg bg-panel2 p-2.5">
        <div className="mb-1 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wide text-muted">
          <CheckCircle2 className="h-3 w-3 text-ok" /> Try this
        </div>
        <ul className="space-y-1">
          {p.tryThis.map((t) => (
            <li key={t} className="flex gap-1.5 text-[11.5px] leading-snug text-ink/90">
              <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-accent" />
              <span>{t}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="mt-2 flex items-start gap-1.5 text-[10.5px] leading-snug text-muted">
        <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0 text-warn" />
        <span>{p.caveat}</span>
      </div>

      <button
        onClick={() => setSection(p.id)}
        className="mt-3 flex items-center justify-center gap-1.5 rounded-lg border border-line py-1.5 text-[11px] font-medium text-accent transition hover:bg-accent/10"
      >
        Open {p.label} <ArrowRight className="h-3 w-3" />
      </button>
    </div>
  );
}

export default function Guide() {
  const setSection = useStore((s) => s.setSection);

  return (
    <div className="fade-in">
      <SectionHeader
        title="Guide — what every page does"
        desc="This dashboard turns the Karnataka groundwater research into an interactive tool. Use this page to learn what each section shows, how to interact with it, and how to read the numbers without being misled."
      >
        <Badge tone="accent">Start here</Badge>
        <Badge>8 analytical pages</Badge>
      </SectionHeader>

      {/* what this is */}
      <Panel className="mb-3">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center">
          <div className="flex-1">
            <div className="mb-1 flex items-center gap-2 text-[13px] font-semibold text-ink">
              <Database className="h-4 w-4 text-accent" /> What this dashboard is
            </div>
            <p className="max-w-3xl text-[12.5px] leading-relaxed text-muted">
              It is a live analytical app over a real groundwater dataset — not a mock-up. Every dot,
              chart and score is served from the project's data and model outputs. Groundwater is
              measured <b className="text-ink">quarterly</b> (Jan, May, Aug, Nov) at{" "}
              <b className="text-ink">1,542 wells</b> across Karnataka from 2013 to 2022.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:w-[440px]">
            <Fact icon={<MapPin className="h-3.5 w-3.5" />} value="1,542" label="wells" />
            <Fact icon={<Droplets className="h-3.5 w-3.5" />} value="39,052" label="quarterly obs" />
            <Fact icon={<CalendarClock className="h-3.5 w-3.5" />} value="2013–22" label="period" />
            <Fact icon={<Target className="h-3.5 w-3.5" />} value="251" label="held-out wells" />
          </div>
        </div>
      </Panel>

      {/* start in 3 steps */}
      <div className="mb-3 grid grid-cols-1 gap-3 md:grid-cols-3">
        <Step n={1} title="Look at the map first" text="See where wells are and how depth varies across the state."
          icon={<Globe2 className="h-4 w-4" />} onClick={() => setSection("map3d")} />
        <Step n={2} title="Pick a district" text="Follow one place over time and compare it with its rainfall."
          icon={<LineChart className="h-4 w-4" />} onClick={() => setSection("temporal")} />
        <Step n={3} title="Check the models" text="Understand how well an unmonitored well can be predicted."
          icon={<BrainCircuit className="h-4 w-4" />} onClick={() => setSection("models")} />
      </div>

      {/* page cards */}
      <div className="mb-1 mt-5 flex items-center gap-2">
        <h3 className="text-[13px] font-semibold text-ink">Page-by-page guide</h3>
        <span className="text-[11px] text-muted">what it is · what to try · what to watch out for</span>
      </div>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        {PAGES.map((p) => <GuideCard key={p.id} p={p} />)}
      </div>

      {/* controls */}
      <Panel className="mt-3">
        <PanelTitle title="Controls you will use everywhere"
          sub="the same interaction patterns appear across pages" />
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {CONTROLS.map((c) => {
            const Icon = c.icon;
            return (
              <div key={c.title} className="flex items-start gap-2.5 rounded-lg bg-panel2 p-2.5">
                <Icon className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
                <div>
                  <div className="text-[12px] font-medium text-ink">{c.title}</div>
                  <div className="text-[11px] leading-snug text-muted">{c.text}</div>
                </div>
              </div>
            );
          })}
        </div>
      </Panel>

      {/* reading results */}
      <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Panel>
          <PanelTitle title="How to read the results"
            sub="three rules that prevent most misunderstandings" />
          <div className="space-y-2">
            <Rule icon={<Gauge className="h-4 w-4" />} title="NSE is a skill score"
              text="1 is perfect, 0 is only as good as the average, below 0 is worse than the average. Small differences (0.005) are usually not meaningful." />
            <Rule icon={<Target className="h-4 w-4" />} title="Tracks are not comparable"
              text="Track A (ungauged), B (neighbour wells) and C (own history) use different information. Never rank a B model against an A model." />
            <Rule icon={<TrendingDown className="h-4 w-4" />} title="Positive dh means deeper"
              text="An anomaly above zero means the water table is lower than its 2013–19 baseline — the usual meaning of “declining”." />
          </div>
        </Panel>

        <Panel>
          <PanelTitle title="Glossary" sub="plain-language definitions of the terms used in the app" />
          <div className="grid grid-cols-1 gap-x-6 sm:grid-cols-2">
            {GLOSSARY.map((g) => (
              <div key={g.term} className="border-b border-line/50 py-1.5">
                <div className="mono text-[11px] font-medium text-accent">{g.term}</div>
                <div className="text-[11px] leading-snug text-muted">{g.meaning}</div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <div className="mt-3 flex items-start gap-2 rounded-lg border border-accent/30 bg-accent/5 p-3 text-[11.5px] leading-relaxed text-muted">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
        <p>
          <b className="text-ink">Where to start:</b> open <b className="text-ink">Spatial</b> to see the
          data, then <b className="text-ink">Temporal</b> to understand one district, then{" "}
          <b className="text-ink">Models</b> to see how predictable an unmonitored well is. The other
          pages add hydrogeology, rainfall and risk context.
        </p>
      </div>
    </div>
  );
}

function Fact({ icon, value, label }: { icon: ReactNode; value: string; label: string }) {
  return (
    <div className="rounded-lg bg-panel2 px-2.5 py-2">
      <div className="flex items-center gap-1 text-muted">{icon}<span className="text-[9px] uppercase tracking-wide">{label}</span></div>
      <div className="mono mt-0.5 text-[15px] font-semibold text-ink">{value}</div>
    </div>
  );
}

function Step({ n, title, text, icon, onClick }: {
  n: number; title: string; text: string; icon: ReactNode; onClick: () => void;
}) {
  return (
    <button onClick={onClick}
      className="panel group flex items-start gap-3 p-3 text-left transition hover:border-accent/40">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/10 text-accent">
        <span className="mono text-[12px] font-semibold">{n}</span>
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5 text-[12.5px] font-medium text-ink">
          {icon} {title}
        </div>
        <div className="mt-0.5 text-[11px] leading-snug text-muted">{text}</div>
      </div>
      <ArrowRight className="mt-1 h-3.5 w-3.5 shrink-0 text-muted transition group-hover:text-accent" />
    </button>
  );
}

function Rule({ icon, title, text }: { icon: ReactNode; title: string; text: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-lg bg-panel2 p-2.5">
      <span className="mt-0.5 text-accent">{icon}</span>
      <div>
        <div className="text-[12px] font-medium text-ink">{title}</div>
        <div className="text-[11px] leading-snug text-muted">{text}</div>
      </div>
    </div>
  );
}
