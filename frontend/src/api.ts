export interface StationInfo {
  code: string;
  name: string;
  weight: number;
  lat: number;
  lon: number;
}

export interface RegionSummary {
  region_id: string;
  name: string;
  short_name: string;
  timezone: string;
  description: string;
  stations: StationInfo[];
  model_version: string | null;
  holdout_wape_pct: number | null;
  holdout_coverage_90_pct: number | null;
  health_status: string | null;
  data_summary: Record<string, string | number>;
}

export interface HistoryPoint {
  timestamp_utc: string;
  timestamp_local: string;
  demand_mw: number;
  temp_f: number;
}

export interface ForecastPoint {
  timestamp_utc: string;
  timestamp_local: string;
  horizon: number;
  p05_mw: number;
  p10_mw: number;
  p50_mw: number;
  p90_mw: number;
  p95_mw: number;
  actual_mw: number | null;
  eia_forecast_mw: number | null;
  temp_f: number;
  cdd: number;
  hdd: number;
}

export interface ShapDriver {
  feature: string;
  label: string;
  feature_value: number;
  shap_mw: number;
}

export interface PeakSummary {
  peak_p50_mw: number;
  peak_p95_mw: number;
  peak_hour_local: string;
  peak_temp_f: number;
  baseline_peak_p50_mw: number;
  peak_delta_mw: number;
  peak_delta_pct: number;
  avg_interval_90_width_mw: number;
}

export interface ForecastResponse {
  region_id: string;
  region_name: string;
  timezone: string;
  model_version: string;
  data_mode: string;
  origin_time_utc: string;
  origin_time_local: string;
  temp_delta_f: number;
  peak_summary: PeakSummary;
  peak_shap_drivers: ShapDriver[];
  history_48h: HistoryPoint[];
  forecast_24h: ForecastPoint[];
}

export interface BenchmarkRow {
  model: string;
  family: string;
  mae_mw: number;
  rmse_mw: number;
  wape_pct: number;
  skill_vs_naive_pct: number;
  mean_pinball_mw?: number;
  coverage_80_pct?: number;
  coverage_90_pct?: number;
  width_80_mw?: number;
  width_90_mw?: number;
  winkler_90_mw?: number;
}

export interface EvaluationResponse {
  region_id: string;
  region_name: string;
  short_name: string;
  data_mode: string;
  model_version: string;
  holdout_window: {
    start_utc: string;
    end_utc: string;
    n_observations: number;
  };
  holdout_benchmarks: BenchmarkRow[];
  horizon_profile: Array<{
    horizon: number;
    mae_mw: number;
    wape_pct: number;
    coverage_90_pct: number;
    width_90_mw: number;
  }>;
  temperature_regimes: Array<{
    regime: string;
    n_samples: number;
    mae_mw: number;
    wape_pct: number;
    coverage_90_pct: number;
  }>;
  reliability_raw: Array<{ nominal_quantile: number; empirical_quantile: number }>;
  reliability_cqr: Array<{ nominal_quantile: number; empirical_quantile: number }>;
  shap_importance: Array<{ feature: string; label: string; mean_abs_shap_mw: number }>;
  weather_noise_sensitivity: Array<{
    temp_noise_sigma_f: number;
    mae_mw: number;
    wape_pct: number;
    coverage_90_pct: number;
  }>;
}

export interface MonitoringResponse {
  region_id: string;
  region_name: string;
  generated_at_utc: string;
  window_days: number;
  health_status: "HEALTHY" | "WARNING" | "RETRAIN_RECOMMENDED";
  reasons: string[];
  summary: {
    recent_wape_pct: number;
    baseline_wape_pct: number;
    wape_ratio: number;
    recent_mae_mw: number;
    recent_coverage_80_pct: number;
    recent_coverage_90_pct: number;
    max_psi: number;
  };
  thresholds: {
    psi_warning: number;
    psi_critical: number;
    wape_degradation_ratio: number;
    min_coverage_90: number;
    min_coverage_80: number;
  };
  feature_drift: Array<{
    feature: string;
    psi: number;
    ks_statistic: number;
    ks_pvalue: number;
    reference_mean: number;
    recent_mean: number;
    mean_shift: number;
    status: "OK" | "WARNING" | "CRITICAL";
  }>;
  rolling_performance: Array<{
    date: string;
    mae_mw: number;
    wape_pct: number;
    coverage_80_pct: number;
    coverage_90_pct: number;
    mean_temp_f: number;
  }>;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  getRegions: () => fetchJson<RegionSummary[]>("/api/v1/regions"),
  getForecast: (region: string) => fetchJson<ForecastResponse>(`/api/v1/forecast/${region}`),
  postWhatIf: (region: string, tempDeltaF: number) =>
    fetchJson<ForecastResponse>(`/api/v1/forecast/${region}/what-if`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ temp_delta_f: tempDeltaF }),
    }),
  getEvaluation: (region: string) => fetchJson<EvaluationResponse>(`/api/v1/evaluation/${region}`),
  getMonitoring: (region: string) => fetchJson<MonitoringResponse>(`/api/v1/monitoring/${region}`),
};
