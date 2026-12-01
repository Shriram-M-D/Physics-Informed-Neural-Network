import { useEffect, useMemo, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import { Play, Pause, Layers } from "lucide-react";
import { useStore } from "../store";
import { api } from "../lib/api";
import { depthColor, anomColor, aquiferColor } from "../lib/colors";
import { fmt, QUARTER_LABELS } from "../lib/format";

interface GridStation {
  id: string; lat: number; lon: number; name: string; district: string;
  aquifer: string; split: string; sen: number | null; dtw: (number | null)[]; dh: (number | null)[];
}

const CARTO = {
  dark: "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
  light: "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png",
};

function styleFor(theme: "dark" | "light"): maplibregl.StyleSpecification {
  const bg = theme === "dark" ? "#070b11" : "#eef2f7";
  return {
    version: 8,
    sources: {
      basemap: {
        type: "raster",
        tiles: [CARTO[theme]],
        tileSize: 256,
        attribution: "© OpenStreetMap © CARTO",
      },
    },
    layers: [
      { id: "bg", type: "background", paint: { "background-color": bg } },
      { id: "basemap", type: "raster", source: "basemap", paint: { "raster-opacity": theme === "dark" ? 0.55 : 0.7 } },
    ],
  };
}

export default function KarnatakaMap() {
  const mapRef = useRef<maplibregl.Map | null>(null);
  const mapDiv = useRef<HTMLDivElement>(null);
  const { theme, colorBy, district, aquifer, quarter, setStation, stationId } = useStore();
  const [grid, setGrid] = useState<{ months: string[]; stations: GridStation[] } | null>(null);
  const [ready, setReady] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [qi, setQi] = useState(0);
  const [showAquifer, setShowAquifer] = useState(true);

  // load data
  useEffect(() => {
    fetch("/api/station_grid").then((r) => r.json()).then(setGrid);
  }, []);

  // quarter index follows store quarter (default Q4 Nov)
  useEffect(() => {
    if (!grid) return;
    const target = grid.months.findIndex((m) => m.slice(5) === quarter);
    // find last occurrence at/before a year with that quarter
    const cands = grid.months.map((m, i) => (m.slice(5) === quarter ? i : -1)).filter((i) => i >= 0);
    setQi(cands.length ? cands[cands.length - 1] : Math.max(0, target));
  }, [grid, quarter]);

  // playback
  useEffect(() => {
    if (!playing || !grid) return;
    const t = setInterval(() => setQi((q) => (q + 1) % grid.months.length), 900);
    return () => clearInterval(t);
  }, [playing, grid]);

  // init map (re-created on theme change)
  useEffect(() => {
    if (!mapDiv.current) return;
    const map = new maplibregl.Map({
      container: mapDiv.current,
      style: styleFor(theme),
      center: [76.2, 15.1],
      zoom: 6.4,
      attributionControl: false,
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    mapRef.current = map;
    map.on("load", () => setReady(true));
    return () => { map.remove(); mapRef.current = null; setReady(false); };
  }, [theme]);

  // add geo sources/layers
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    let cancelled = false;
    Promise.all([api.geo("karnataka") as Promise<any>, api.geo("aquifer") as Promise<any>]).then(([ka, aq]) => {
      if (cancelled || !mapRef.current) return;
      const m = mapRef.current;
      if (!m.getSource("karnataka")) {
        m.addSource("karnataka", { type: "geojson", data: ka });
        m.addLayer({ id: "ka-fill", type: "fill", source: "karnataka", paint: { "fill-color": "var(--accent)", "fill-opacity": 0.04 } });
        m.addLayer({ id: "ka-line", type: "line", source: "karnataka", paint: { "line-color": "#2dd4bf", "line-width": 1.4, "line-opacity": 0.8 } });
      }
      if (!m.getSource("aquifer")) {
        m.addSource("aquifer", { type: "geojson", data: aq });
        m.addLayer({ id: "aq-fill", type: "fill", source: "aquifer", paint: {
          "fill-color": ["match", ["get", "pas_name"],
            "Banded Gneissic Complex", "#38bdf8", "Basalt", "#f59e0b", "Schist", "#a78bfa",
            "Laterite", "#f97316", "Alluvium", "#22d3ee", "Limestone", "#34d399", "Sandstone", "#facc15", "#64748b"],
          "fill-opacity": 0.12 } });
      }
    });
    return () => { cancelled = true; };
  }, [ready]);

  // toggle aquifer visibility
  useEffect(() => {
    const m = mapRef.current;
    if (!m || !ready || !m.getLayer("aq-fill")) return;
    m.setLayoutProperty("aq-fill", "visibility", showAquifer ? "visible" : "none");
  }, [showAquifer, ready]);

  // station features at current quarter
  const features = useMemo(() => {
    if (!grid) return { type: "FeatureCollection", features: [] } as any;
    const q = qi;
    const feats = grid.stations
      .filter((s) => (district ? s.district === district : true))
      .filter((s) => (aquifer ? s.aquifer === aquifer : true))
      .map((s) => ({
        type: "Feature" as const,
        geometry: { type: "Point" as const, coordinates: [s.lon, s.lat] },
        properties: {
          id: s.id, name: s.name, district: s.district, aquifer: s.aquifer, split: s.split,
          dtw: s.dtw[q], dh: s.dh[q], sen: s.sen,
        },
      }));
    return { type: "FeatureCollection", features: feats } as any;
  }, [grid, qi, district, aquifer]);

  // color expression
  const colorExpr = useMemo(() => {
    if (colorBy === "depth") {
      return ["case", ["==", ["get", "dtw"], null], "#64748b",
        ["interpolate", ["linear"], ["get", "dtw"], 0, "#0e7490", 5, "#22d3ee", 10, "#a3e635", 15, "#facc15", 22, "#f97316", 32, "#dc2626"]] as any;
    }
    if (colorBy === "anomaly") {
      return ["case", ["==", ["get", "dh"], null], "#64748b",
        ["interpolate", ["linear"], ["get", "dh"], -8, "#1d4ed8", -3, "#38bdf8", 0, "#a7f3d0", 3, "#fb923c", 8, "#b91c1c"]] as any;
    }
    if (colorBy === "trend") {
      return ["case", ["==", ["get", "sen"], null], "#64748b",
        ["interpolate", ["linear"], ["get", "sen"], -1.5, "#16a34a", 0, "#facc15", 1.5, "#dc2626"]] as any;
    }
    return ["match", ["get", "aquifer"],
      "Banded Gneissic Complex", "#38bdf8", "Basalt", "#f59e0b", "Schist", "#a78bfa",
      "Laterite", "#f97316", "Alluvium", "#22d3ee", "Limestone", "#34d399", "Sandstone", "#facc15", "#64748b"] as any;
  }, [colorBy]);

  // update station layer
  useEffect(() => {
    const m = mapRef.current;
    if (!m || !ready) return;
    const src = m.getSource("stations") as maplibregl.GeoJSONSource | undefined;
    if (src) {
      src.setData(features);
      // colour-by changes only alter paint properties, so update them in place
      if (m.getLayer("stations")) m.setPaintProperty("stations", "circle-color", colorExpr as any);
      return;
    }
    m.addSource("stations", { type: "geojson", data: features });
    m.addLayer({
      id: "stations", type: "circle", source: "stations",
      paint: {
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, 2.6, 9, 6, 12, 9],
        "circle-color": colorExpr as any,
        "circle-stroke-color": "rgba(255,255,255,0.5)",
        "circle-stroke-width": 0.6,
        "circle-opacity": 0.92,
      },
    });
    m.on("click", "stations", (e) => {
      const f = e.features?.[0];
      if (!f) return;
      const p = f.properties as any;
      const coord = (f.geometry as any).coordinates.slice();
      useStore.getState().setStation(p.id);
      new maplibregl.Popup({ closeButton: true, offset: 10 })
        .setLngLat(coord)
        .setHTML(`<div style="font-weight:600;margin-bottom:3px">${p.name}</div>
          <div style="color:var(--muted)">${p.district} · ${p.split}</div>
          <div style="margin-top:5px">Depth: <b>${p.dtw ?? "—"} m</b></div>
          <div>Anomaly: <b>${p.dh == null ? "—" : (p.dh > 0 ? "+" : "") + p.dh} m</b></div>
          <div>Aquifer: ${p.aquifer}</div>`)
        .addTo(m);
    });
    m.on("mouseenter", "stations", () => (m.getCanvas().style.cursor = "pointer"));
    m.on("mouseleave", "stations", () => (m.getCanvas().style.cursor = ""));
  }, [ready, features, colorExpr]);

  // highlight selected
  useEffect(() => {
    const m = mapRef.current;
    if (!m || !ready || !m.getLayer("stations")) return;
    m.setPaintProperty("stations", "circle-stroke-color",
      ["case", ["==", ["get", "id"], stationId ?? "__none__"], "#ffffff", "rgba(255,255,255,0.5)"]);
    m.setPaintProperty("stations", "circle-stroke-width",
      ["case", ["==", ["get", "id"], stationId ?? "__none__"], 2.4, 0.6]);
  }, [stationId, ready]);

  const legend = colorBy === "depth"
    ? { title: "Depth to water (m bgl)", stops: [0, 5, 10, 15, 22, 32], color: (v: number) => depthColor(v, 0, 32) }
    : colorBy === "anomaly"
    ? { title: "Anomaly vs 2013–19 (m)", stops: [-8, -3, 0, 3, 8], color: (v: number) => anomColor(v, -8, 8) }
    : colorBy === "trend"
    ? { title: "Trend (m/yr, + = deepening)", stops: [-1.5, 0, 1.5], color: (v: number) => anomColor(v, -1.5, 1.5) }
    : { title: "Aquifer", stops: [], color: () => "#64748b" };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-xl border border-line">
      <div ref={mapDiv} className="absolute inset-0" />

      {/* top-left controls */}
      <div className="absolute left-3 top-3 z-10 flex flex-col gap-2">
        <div className="panel flex items-center gap-1 p-1">
          {(["depth", "anomaly", "trend", "aquifer"] as const).map((c) => (
            <button key={c} onClick={() => useStore.getState().setColorBy(c)}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium capitalize transition ${colorBy === c ? "bg-accent/15 text-accent" : "text-muted hover:text-ink"}`}>
              {c}
            </button>
          ))}
        </div>
        <button onClick={() => setShowAquifer((v) => !v)}
          className={`panel flex items-center gap-1.5 px-2.5 py-1.5 text-[11px] ${showAquifer ? "text-accent" : "text-muted"}`}>
          <Layers className="h-3.5 w-3.5" /> Aquifer overlay
        </button>
      </div>

      {/* legend */}
      <div className="absolute bottom-16 left-3 z-10 panel w-56 p-3">
        <div className="mb-1.5 text-[11px] font-medium text-ink">{legend.title}</div>
        {colorBy === "aquifer" ? (
          <div className="grid grid-cols-2 gap-1">
            {["Banded Gneissic Complex", "Basalt", "Schist", "Laterite", "Alluvium", "Limestone", "Sandstone"].map((a) => (
              <div key={a} className="flex items-center gap-1.5 text-[10px] text-muted">
                <span className="h-2 w-2 rounded-full" style={{ background: aquiferColor(a) }} />
                <span className="truncate">{a}</span>
              </div>
            ))}
          </div>
        ) : (
          <>
            <div className="h-2 w-full rounded" style={{
              background: `linear-gradient(90deg, ${legend.stops.map((s) => legend.color(s)).join(",")})` }} />
            <div className="mt-1 flex justify-between text-[10px] text-muted">
              {legend.stops.map((s) => <span key={s}>{s}</span>)}
            </div>
          </>
        )}
      </div>

      {/* time slider */}
      <div className="absolute bottom-3 left-3 right-3 z-10 panel flex items-center gap-3 px-3 py-2">
        <button onClick={() => setPlaying((p) => !p)} className="text-accent">
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
        </button>
        <input type="range" min={0} max={(grid?.months.length ?? 1) - 1} value={qi}
          onChange={(e) => { setPlaying(false); setQi(parseInt(e.target.value)); }}
          className="h-1 flex-1 cursor-pointer appearance-none rounded bg-line accent-accent" />
        <div className="mono w-28 text-right text-[11px] text-ink">
          {grid ? fmt.month(grid.months[qi]) : "—"}
          <span className="ml-1 text-muted">{grid ? QUARTER_LABELS[grid.months[qi]?.slice(5)]?.split(" ")[0] : ""}</span>
        </div>
      </div>
    </div>
  );
}
