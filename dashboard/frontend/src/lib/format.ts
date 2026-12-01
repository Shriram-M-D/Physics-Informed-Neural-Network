export const fmt = {
  n: (v: number | null | undefined, d = 0) =>
    v == null || !isFinite(v) ? "—" : v.toLocaleString("en-IN", { maximumFractionDigits: d, minimumFractionDigits: d }),
  f: (v: number | null | undefined, d = 2) =>
    v == null || !isFinite(v) ? "—" : v.toFixed(d),
  sign: (v: number | null | undefined, d = 2) =>
    v == null || !isFinite(v) ? "—" : (v >= 0 ? "+" : "") + v.toFixed(d),
  pct: (v: number | null | undefined, d = 1) =>
    v == null || !isFinite(v) ? "—" : (v * 100).toFixed(d) + "%",
  month: (m: string) => {
    const [y, mo] = m.split("-");
    const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    return `${names[parseInt(mo) - 1]} ${y}`;
  },
};

export const QUARTER_MONTHS = ["01", "05", "08", "11"];
export const QUARTER_LABELS: Record<string, string> = {
  "01": "Q1 · Jan", "05": "Q2 · May", "08": "Q3 · Aug", "11": "Q4 · Nov",
};
