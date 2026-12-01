// Scientific colour scales for groundwater depth and anomaly.

type RGB = [number, number, number];

function hex(h: string): RGB {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }
function mix(a: RGB, b: RGB, t: number): RGB {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}
function rgbStr(c: RGB) { return `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`; }

const DEPTH_STOPS = ["#0e7490", "#22d3ee", "#a3e635", "#facc15", "#f97316", "#dc2626"].map(hex);
const ANOM_STOPS = ["#1d4ed8", "#38bdf8", "#a7f3d0", "#fde68a", "#fb923c", "#b91c1c"].map(hex);

function scale(stops: RGB[], v: number, lo: number, hi: number): string {
  if (!isFinite(v)) return "var(--muted)";
  const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1)));
  const x = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  return rgbStr(mix(stops[i], stops[i + 1], x - i));
}

export const depthColor = (v: number, lo = 0, hi = 30) => scale(DEPTH_STOPS, v, lo, hi);
export const anomColor = (v: number, lo = -8, hi = 8) => scale(ANOM_STOPS, v, lo, hi);

export const AQUIFER_COLORS: Record<string, string> = {
  "Banded Gneissic Complex": "#38bdf8",
  Basalt: "#f59e0b",
  Schist: "#a78bfa",
  Laterite: "#f97316",
  Alluvium: "#22d3ee",
  Limestone: "#34d399",
  Sandstone: "#facc15",
  Unclassified: "#64748b",
};

export function aquiferColor(name?: string | null) {
  return AQUIFER_COLORS[name || "Unclassified"] || "#64748b";
}

export const SERIES_COLORS = {
  dtw: "#38bdf8",
  dh: "#2dd4bf",
  rain: "#60a5fa",
  rain3m: "#818cf8",
  soil: "#34d399",
  grace: "#f59e0b",
  pred: "#f472b6",
};
