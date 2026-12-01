import { useEffect } from "react";
import {
  LayoutDashboard, Globe2, LineChart, Layers, CloudRain, BrainCircuit,
  CalendarClock, ShieldAlert, Droplets, BookOpen,
} from "lucide-react";
import { useStore, Section } from "./store";
import { ThemeToggle, Badge } from "./components/ui";
import Guide from "./sections/Guide";
import Overview from "./sections/Overview";
import Map3D from "./sections/Map3D";
import Temporal from "./sections/Temporal";
import Hydro from "./sections/Hydro";
import Rainfall from "./sections/Rainfall";
import Models from "./sections/Models";
import Forecast from "./sections/Forecast";
import Risk from "./sections/Risk";

const NAV: { id: Section; label: string; icon: any; hint: string }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, hint: "Executive summary" },
  { id: "map3d", label: "Spatial", icon: Globe2, hint: "Map & 3D field" },
  { id: "temporal", label: "Temporal", icon: LineChart, hint: "Time explorer" },
  { id: "hydro", label: "Hydrogeology", icon: Layers, hint: "Aquifers & geology" },
  { id: "rainfall", label: "Rainfall", icon: CloudRain, hint: "Rain–GW coupling" },
  { id: "models", label: "Models", icon: BrainCircuit, hint: "AI intelligence" },
  { id: "forecast", label: "Forecast", icon: CalendarClock, hint: "Track C" },
  { id: "risk", label: "Risk", icon: ShieldAlert, hint: "Decision support" },
];

function SectionView({ section }: { section: Section }) {
  switch (section) {
    case "guide": return <Guide />;
    case "overview": return <Overview />;
    case "map3d": return <Map3D />;
    case "temporal": return <Temporal />;
    case "hydro": return <Hydro />;
    case "rainfall": return <Rainfall />;
    case "models": return <Models />;
    case "forecast": return <Forecast />;
    case "risk": return <Risk />;
  }
}

export default function App() {
  const { section, setSection, theme } = useStore();

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    document.documentElement.classList.toggle("light", theme === "light");
  }, [theme]);

  return (
    <div className="flex h-full min-h-screen bg-bg text-ink">
      {/* sidebar */}
      <aside className="sticky top-0 hidden h-screen w-[218px] shrink-0 flex-col border-r border-line bg-panel/60 backdrop-blur md:flex">
        <div className="flex items-center gap-2.5 border-b border-line px-4 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent/15 text-accent">
            <Droplets className="h-5 w-5" />
          </div>
          <div>
            <div className="text-[13px] font-semibold leading-tight">Groundwater</div>
            <div className="text-[10px] text-muted">Karnataka Intelligence</div>
          </div>
        </div>

        <nav className="flex-1 space-y-0.5 overflow-y-auto p-2">
          {NAV.map((n) => {
            const Icon = n.icon;
            const active = section === n.id;
            return (
              <button key={n.id} onClick={() => setSection(n.id)}
                className={`group flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left transition ${
                  active ? "bg-accent/10 text-accent" : "text-muted hover:bg-panel2 hover:text-ink"}`}>
                <Icon className="h-4 w-4 shrink-0" />
                <span className="flex-1">
                  <span className="block text-[12.5px] font-medium leading-tight">{n.label}</span>
                  <span className="block text-[10px] text-muted/70">{n.hint}</span>
                </span>
                {active && <span className="h-1.5 w-1.5 rounded-full bg-accent" />}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-line p-3">
          <div className="rounded-lg bg-panel2 p-2.5">
            <div className="mb-1 flex items-center gap-1.5 text-[10px] text-muted">
              <span className="h-1.5 w-1.5 rounded-full bg-ok pulse-dot" /> Live · real artifacts
            </div>
            <p className="text-[10px] leading-snug text-muted/80">
              39,052 quarterly observations · 1,542 wells · 251 held-out
            </p>
          </div>
        </div>
      </aside>

      {/* main */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex items-center justify-between gap-3 border-b border-line bg-bg/85 px-4 py-2.5 backdrop-blur md:px-6">
          <div className="flex items-center gap-2">
            <span className="text-[13px] font-semibold tracking-tight">
              {NAV.find((n) => n.id === section)?.label}
            </span>
            <span className="hidden text-[11px] text-muted sm:inline">
              / {NAV.find((n) => n.id === section)?.hint}
            </span>
          </div>
          <div className="flex items-center gap-2">
            <Badge tone="accent">Spatial CV · 251 wells</Badge>
            <Badge>Track A/B/C separated</Badge>
            <button
              onClick={() => setSection("guide")}
              title="Open the guide"
              aria-label="Open the guide"
              className="flex h-7 w-7 items-center justify-center rounded-md border border-line text-muted transition hover:bg-panel2 hover:text-accent"
            >
              <BookOpen className="h-3.5 w-3.5" />
            </button>
            <ThemeToggle />
          </div>
        </header>

        <main className="min-w-0 flex-1 px-3 py-4 md:px-6 md:py-5">
          <div key={section} className="fade-in">
            <SectionView section={section} />
          </div>
        </main>

        {/* mobile nav */}
        <nav className="sticky bottom-0 z-20 flex items-center gap-0.5 overflow-x-auto border-t border-line bg-panel/95 px-1 py-1.5 backdrop-blur md:hidden">
          {NAV.map((n) => {
            const Icon = n.icon;
            const active = section === n.id;
            return (
              <button key={n.id} onClick={() => setSection(n.id)}
                className={`flex shrink-0 flex-col items-center gap-0.5 rounded-md px-2 py-1 text-[9px] ${active ? "text-accent" : "text-muted"}`}>
                <Icon className="h-4 w-4" /> {n.label}
              </button>
            );
          })}
        </nav>
      </div>
    </div>
  );
}
