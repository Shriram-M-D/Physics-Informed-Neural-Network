import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { useStore } from "../store";
import { baseOption } from "../lib/chartTheme";

function deepMerge(a: any, b: any): any {
  if (Array.isArray(b)) return b;
  if (typeof b === "object" && b !== null && typeof a === "object" && a !== null) {
    const out: any = { ...a };
    for (const k of Object.keys(b)) out[k] = deepMerge(a[k], b[k]);
    return out;
  }
  return b === undefined ? a : b;
}

/**
 * Thin ECharts wrapper.
 *
 * Renders directly with the echarts API and forces a synchronous paint after each
 * option change (`refreshImmediately`). This keeps charts correct in contexts where
 * requestAnimationFrame is throttled or paused (background tabs, print, screenshots)
 * and avoids the `finished`-event handshake used by echarts-for-react.
 */
export default function EChart({
  option, height = 260, onEvents,
}: {
  option: Record<string, unknown>;
  height?: number | string;
  onEvents?: Record<string, (p: unknown) => void>;
}) {
  const el = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const theme = useStore((s) => s.theme);

  useEffect(() => {
    if (!el.current) return;
    const c = echarts.init(el.current, undefined, { renderer: "canvas" });
    chart.current = c;
    const ro = new ResizeObserver(() => {
      c.resize();
      try { c.getZr().refreshImmediately(); } catch { /* noop */ }
    });
    ro.observe(el.current);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    const c = chart.current;
    if (!c) return;
    const merged = deepMerge(baseOption(), option);
    c.setOption(merged, { notMerge: true, lazyUpdate: false });
    c.resize();
    try { c.getZr().refreshImmediately(); } catch { /* noop */ }

    if (onEvents) {
      for (const [evt, handler] of Object.entries(onEvents)) {
        c.off(evt);
        c.on(evt, handler as any);
      }
    }
    // re-paint once more on the next tick, in case layout settled late
    const id = window.setTimeout(() => {
      try { c.resize(); c.getZr().refreshImmediately(); } catch { /* noop */ }
    }, 0);
    return () => window.clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [option, theme]);

  return <div ref={el} style={{ height, width: "100%" }} />;
}
