import { ReactNode } from "react";
import clsx from "clsx";
import { Moon, Sun, AlertTriangle, Loader2 } from "lucide-react";
import { useStore } from "../store";

export function Panel({ className, children }: { className?: string; children: ReactNode }) {
  return <div className={clsx("panel p-4", className)}>{children}</div>;
}

export function PanelTitle({ title, sub, right }: { title: string; sub?: string; right?: ReactNode }) {
  return (
    <div className="mb-3 flex items-start justify-between gap-3">
      <div>
        <h3 className="text-[13px] font-semibold tracking-wide text-ink">{title}</h3>
        {sub && <p className="mt-0.5 text-[11px] text-muted">{sub}</p>}
      </div>
      {right}
    </div>
  );
}

export function StatCard({
  label, value, unit, hint, tone = "default", icon,
}: {
  label: string; value: string; unit?: string; hint?: string;
  tone?: "default" | "ok" | "warn" | "danger" | "accent"; icon?: ReactNode;
}) {
  const toneColor =
    tone === "ok" ? "text-ok" : tone === "warn" ? "text-warn" :
    tone === "danger" ? "text-danger" : tone === "accent" ? "text-accent" : "text-ink";
  return (
    <div className="panel relative overflow-hidden p-4">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted">{label}</span>
        {icon && <span className="text-muted">{icon}</span>}
      </div>
      <div className="mt-2 flex items-baseline gap-1.5">
        <span className={clsx("mono text-2xl font-semibold", toneColor)}>{value}</span>
        {unit && <span className="text-xs text-muted">{unit}</span>}
      </div>
      {hint && <p className="mt-1 text-[11px] text-muted">{hint}</p>}
    </div>
  );
}

export function Badge({ children, tone = "default" }: { children: ReactNode; tone?: "default" | "ok" | "warn" | "danger" | "accent" }) {
  const map = {
    default: "border-line text-muted",
    ok: "border-ok/40 text-ok bg-ok/5",
    warn: "border-warn/40 text-warn bg-warn/5",
    danger: "border-danger/40 text-danger bg-danger/5",
    accent: "border-accent/40 text-accent bg-accent/5",
  };
  return <span className={clsx("inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-medium", map[tone])}>{children}</span>;
}

export function SectionHeader({ title, desc, children }: { title: string; desc?: string; children?: ReactNode }) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h2 className="text-xl font-semibold tracking-tight text-ink">{title}</h2>
        {desc && <p className="mt-1 max-w-3xl text-[13px] leading-relaxed text-muted">{desc}</p>}
      </div>
      <div className="flex items-center gap-2">{children}</div>
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-muted">
      <Loader2 className="h-4 w-4 animate-spin" />
      <span className="text-xs">{label || "Loading…"}</span>
    </div>
  );
}

export function ErrorState({ msg }: { msg: string }) {
  return (
    <div className="flex items-center gap-2 rounded-lg border border-danger/30 bg-danger/5 p-3 text-xs text-danger">
      <AlertTriangle className="h-4 w-4" /> {msg}
    </div>
  );
}

export function ThemeToggle() {
  const { theme, toggleTheme } = useStore();
  return (
    <button
      onClick={toggleTheme}
      className="flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-panel text-muted transition hover:text-ink"
      title="Toggle theme"
    >
      {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </button>
  );
}
