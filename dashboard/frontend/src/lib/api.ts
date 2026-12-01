const BASE = "/api";

async function get<T>(path: string): Promise<T> {
  const r = await fetch(BASE + path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json() as Promise<T>;
}

export interface Overview {
  n_stations: number;
  n_obs: number;
  date_range: [string, string];
  split_counts: Record<string, number>;
  depth: { mean: number; median: number; p10: number; p90: number; min: number; max: number;
    hist: { bin: number; count: number }[] };
  anomaly: { mean: number; std: number; frac_negative: number };
  trend: { frac_declining: number; mean_sen_slope_m_per_yr: number; n_stations_trend: number };
  yearly_dh: { year: number; dh: number }[];
  yearly_rain: { year: number; rain: number }[];
  model: { best_ungauged_nse: number | null; best_semigauged_nse: number | null };
  coverage: { stations_per_district_median: number; monitoring_gap_districts: string[] };
}

export interface Station {
  station_id: string; name: string; lat: number; lon: number; district: string;
  basin: string; split: string; elev: number; aquifer: string; aquifer_age: string;
  n_obs: number; mean_dtw: number; mean_dh: number; sen_slope: number; mk_p: number;
}

export interface StationSeries {
  station: Station;
  series: { month: string; dtw: number | null; dh: number | null; head: number | null;
    rain: number | null; rain3m: number | null; gwetroot: number | null; grace: number | null }[];
}

export interface DistrictStat {
  district: string; n_stations: number; mean_dtw: number; median_dtw: number;
  mean_sen: number; median_sen: number; frac_declining: number; mean_elev: number;
  lat: number; lon: number;
}

export interface DistrictSeries {
  district: DistrictStat;
  monthly: { month: string; dtw: number; dh: number; rain: number; rain3m: number;
    gwetroot: number; grace: number }[];
  daily_rain: { date: string; rain: number }[];
}

export interface Hydro {
  aquifers: { aquifer: string; n_stations: number; mean_dtw: number; mean_sen: number;
    std_sen: number; mean_elev: number }[];
  ages: { aquifer_age: string; n: number; mean_dtw: number; mean_sen: number }[];
  aquifer_district: { aquifer: string; district: string; n: number }[];
}

export interface LagResp {
  lag_curve: { lag_months: number; corr_rain3m: number | null; corr_soilmoisture: number | null }[];
  district_peak: { district: string; corr: number; lag: number }[];
  note: string;
}

export interface ModelRow {
  model: string; track: string; pooled_nse: number | null; per_well_nse: number | null;
  rmse: number | null; kge: number | null; note: string;
}
export interface ModelsResp {
  leaderboard: ModelRow[];
  ablation: Record<string, { pooled_nse: number; per_well_median_nse: number; rmse: number; n_feats: number }>;
  significance: Record<string, { mean_diff: number; ci95: [number, number]; p_new_better: number }>;
  baseline: Record<string, unknown>;
  feature_groups: Record<string, string[]>;
}

export interface Predictions {
  models: string[];
  per_station: Record<string, { station_id: string; rmse: number; bias: number; nse: number | null }[]>;
  scatter: { obs: number; pred: number }[];
  scatter_by_model?: Record<string, { obs: number; pred: number }[]>;
  default_model: string;
}

export interface RiskResp {
  ranking: { district: string; n_stations: number; mean_dtw: number; median_sen: number;
    frac_declining: number; risk_score: number; z_decline: number; z_depth: number; z_gap: number }[];
  note: string;
}

export interface Insight {
  kind: string; title: string; region: string; period: string; evidence: string;
  metric: Record<string, number>; confidence: string; link: string;
}

export interface ForecastResp {
  available: boolean;
  raw_keys?: string[];
  baselines?: Record<string, unknown>;
  data?: Record<string, unknown>;
}

export const api = {
  health: () => get<{ ok: boolean; rows: number; stations: number }>("/health"),
  overview: () => get<Overview>("/overview"),
  stations: () => get<{ count: number; stations: Station[] }>("/stations"),
  station: (id: string) => get<StationSeries>(`/station/${encodeURIComponent(id)}`),
  districts: () => get<{ districts: DistrictStat[] }>("/districts"),
  district: (name: string) => get<DistrictSeries>(`/district/${encodeURIComponent(name)}`),
  hydro: () => get<Hydro>("/hydrogeology"),
  lag: (group = "district", name?: string) =>
    get<LagResp>(`/rainfall/lag?group=${group}${name ? `&name=${encodeURIComponent(name)}` : ""}`),
  models: () => get<ModelsResp>("/models"),
  predictions: () => get<Predictions>("/predictions"),
  risk: () => get<RiskResp>("/risk"),
  insights: () => get<{ insights: Insight[] }>("/insights"),
  forecast: () => get<ForecastResp>("/forecast"),
  geo: (name: string) => get<unknown>(`/geo/${name}`),
};
