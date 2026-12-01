import { useStore } from "../store";

export function chartColors() {
  const theme = useStore.getState().theme;
  const light = theme === "light";
  return {
    text: light ? "#334155" : "#9fb0c6",
    muted: light ? "#64748b" : "#6b7d93",
    line: light ? "#e2e8f0" : "#1c2b3d",
    panel: light ? "#ffffff" : "#0e1621",
    accent: light ? "#0d9488" : "#2dd4bf",
    accent2: light ? "#0284c7" : "#38bdf8",
    warn: light ? "#b45309" : "#f59e0b",
    danger: light ? "#dc2626" : "#ef4444",
    ok: light ? "#16a34a" : "#22c55e",
    light,
  };
}

export function baseOption(): Record<string, unknown> {
  const c = chartColors();
  return {
    backgroundColor: "transparent",
    // deterministic, synchronous rendering: no dependency on the animation loop
    animation: false,
    textStyle: { color: c.text, fontFamily: "Inter" },
    grid: { left: 46, right: 18, top: 30, bottom: 34 },
    tooltip: {
      backgroundColor: c.panel,
      borderColor: c.line,
      textStyle: { color: c.text, fontSize: 12 },
      confine: true,
    },
    legend: { textStyle: { color: c.text, fontSize: 11 }, icon: "roundRect", itemWidth: 10, itemHeight: 10 },
    xAxis: {
      axisLine: { lineStyle: { color: c.line } },
      axisLabel: { color: c.muted, fontSize: 10 },
      splitLine: { show: false },
    },
    yAxis: {
      axisLine: { show: false },
      axisLabel: { color: c.muted, fontSize: 10 },
      splitLine: { lineStyle: { color: c.line, type: "dashed" } },
    },
  };
}
