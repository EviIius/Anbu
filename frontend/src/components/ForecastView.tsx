import React, { useState } from "react";
import { Activity, Flame, ShieldCheck, Thermometer, TrendingUp } from "lucide-react";
import type { ForecastResponse, RegionSummary } from "../api";
import { PlotlyChart } from "./PlotlyChart";

interface ForecastViewProps {
  region: RegionSummary;
  forecast: ForecastResponse;
  tempDeltaF: number;
  simulating: boolean;
  onTempDeltaChange: (delta: number) => void;
}

const PRESETS = [
  { label: "Cold Snap (-8°F)", delta: -8 },
  { label: "Cooler (-4°F)", delta: -4 },
  { label: "Baseline (0°F)", delta: 0 },
  { label: "Heatwave (+6°F)", delta: 6 },
  { label: "Extreme (+10°F)", delta: 10 },
];

export const ForecastView: React.FC<ForecastViewProps> = ({
  region,
  forecast,
  tempDeltaF,
  simulating,
  onTempDeltaChange,
}) => {
  const [showBenchmarks, setShowBenchmarks] = useState(true);
  const { peak_summary: peak, history_48h: hist, forecast_24h: fc } = forecast;

  const histX = hist.map((p) => p.timestamp_local);
  const histY = hist.map((p) => p.demand_mw);

  const fcX = fc.map((p) => p.timestamp_local);
  const p05 = fc.map((p) => p.p05_mw);
  const p10 = fc.map((p) => p.p10_mw);
  const p50 = fc.map((p) => p.p50_mw);
  const p90 = fc.map((p) => p.p90_mw);
  const p95 = fc.map((p) => p.p95_mw);
  const actuals = fc.map((p) => p.actual_mw);
  const eia = fc.map((p) => p.eia_forecast_mw);

  // Connect the last historical observation smoothly into P50
  const lastHist = hist[hist.length - 1];
  const traces: Record<string, unknown>[] = [
    {
      name: "90% Conformal Band (P05–P95)",
      x: [...fcX, ...[...fcX].reverse()],
      y: [...p95, ...[...p05].reverse()],
      fill: "toself",
      fillcolor: "rgba(56, 189, 248, 0.14)",
      line: { color: "transparent" },
      type: "scatter",
      hoverinfo: "skip",
    },
    {
      name: "80% Conformal Band (P10–P90)",
      x: [...fcX, ...[...fcX].reverse()],
      y: [...p90, ...[...p10].reverse()],
      fill: "toself",
      fillcolor: "rgba(56, 189, 248, 0.28)",
      line: { color: "transparent" },
      type: "scatter",
      hoverinfo: "skip",
    },
    {
      name: "Recent Actuals (48h)",
      x: histX,
      y: histY,
      type: "scatter",
      mode: "lines",
      line: { color: "#94a3b8", width: 2 },
      hovertemplate: "%{y:,.0f} MW<extra>History</extra>",
    },
    {
      name: tempDeltaF === 0 ? "GridPulse Median (P50)" : `What-If Median (${tempDeltaF > 0 ? "+" : ""}${tempDeltaF}°F)`,
      x: lastHist ? [lastHist.timestamp_local, ...fcX] : fcX,
      y: lastHist ? [lastHist.demand_mw, ...p50] : p50,
      type: "scatter",
      mode: "lines",
      line: { color: tempDeltaF === 0 ? "#38bdf8" : "#fb7185", width: 2.8 },
      hovertemplate: "%{y:,.0f} MW<extra>P50 Forecast</extra>",
    },
    {
      name: "Upper 95th Percentile (P95)",
      x: fcX,
      y: p95,
      type: "scatter",
      mode: "lines",
      line: { color: "rgba(56,189,248,0.5)", width: 1, dash: "dot" },
      hovertemplate: "%{y:,.0f} MW<extra>P95 Reserve</extra>",
    },
    {
      name: "Lower 5th Percentile (P05)",
      x: fcX,
      y: p05,
      type: "scatter",
      mode: "lines",
      line: { color: "rgba(56,189,248,0.5)", width: 1, dash: "dot" },
      hovertemplate: "%{y:,.0f} MW<extra>P05 Floor</extra>",
    },
  ];

  if (showBenchmarks && tempDeltaF === 0) {
    if (eia.some((v) => v !== null)) {
      traces.push({
        name: "EIA Day-Ahead (DF)",
        x: fcX,
        y: eia,
        type: "scatter",
        mode: "lines",
        line: { color: "#f59e0b", width: 1.8, dash: "dash" },
        hovertemplate: "%{y:,.0f} MW<extra>EIA DF</extra>",
      });
    }
    if (actuals.some((v) => v !== null)) {
      traces.push({
        name: "Realized Demand",
        x: fcX,
        y: actuals,
        type: "scatter",
        mode: "lines+markers",
        marker: { size: 4, color: "#f8fafc" },
        line: { color: "#f8fafc", width: 1.8 },
        hovertemplate: "%{y:,.0f} MW<extra>Actual</extra>",
      });
    }
  }

  const originTime = lastHist?.timestamp_local;
  const maxAbsShap = Math.max(
    ...forecast.peak_shap_drivers.map((d) => Math.abs(d.shap_mw)),
    1
  );

  return (
    <div className="space-y-5">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Forecast Peak (P50)</span>
            <TrendingUp className="h-4 w-4 text-sky-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-bold text-slate-50">
              {peak.peak_p50_mw.toLocaleString()}
            </span>
            <span className="text-xs text-slate-400">MW</span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            {peak.peak_hour_local} · {peak.peak_temp_f}°F
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>95th Reserve Bound (P95)</span>
            <Flame className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-bold text-amber-300">
              {peak.peak_p95_mw.toLocaleString()}
            </span>
            <span className="text-xs text-slate-400">MW</span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Avg 90% Band Width: {peak.avg_interval_90_width_mw.toLocaleString()} MW
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Holdout Accuracy (WAPE)</span>
            <Activity className="h-4 w-4 text-teal-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-bold text-teal-300">
              {region.holdout_wape_pct != null ? `${region.holdout_wape_pct.toFixed(2)}%` : "—"}
            </span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            LightGBM Quantile + Split CQR
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs uppercase tracking-wider text-slate-400">
            <span>Empirical 90% Coverage</span>
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-bold text-emerald-300">
              {region.holdout_coverage_90_pct != null
                ? `${region.holdout_coverage_90_pct.toFixed(1)}%`
                : "—"}
            </span>
            <span className="text-xs text-slate-400">target 90%</span>
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Origin: {forecast.origin_time_local}
          </div>
        </div>
      </div>

      {/* Interactive What-If Temperature Shock Bar */}
      <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400">
              <Thermometer className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-semibold text-slate-100">
                What-If Temperature Shock Simulator
              </div>
              <div className="text-xs text-slate-400">
                Perturb the next 24h regional weather forecast and recompute thermal features & conformal intervals live.
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.delta}
                onClick={() => onTempDeltaChange(p.delta)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  tempDeltaF === p.delta
                    ? "bg-sky-500 text-slate-950"
                    : "border border-slate-700 bg-slate-800/70 text-slate-300 hover:border-slate-500"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center">
          <input
            type="range"
            min={-10}
            max={10}
            step={1}
            value={tempDeltaF}
            onChange={(e) => onTempDeltaChange(Number(e.target.value))}
            className="h-2 flex-1 cursor-pointer appearance-none rounded-lg bg-slate-800"
          />
          <div className="flex items-center gap-3">
            <span className="w-24 text-right font-mono text-sm font-semibold text-sky-300">
              {tempDeltaF > 0 ? `+${tempDeltaF}°F` : `${tempDeltaF}°F`}
            </span>
            {tempDeltaF !== 0 && (
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-semibold ${
                  peak.peak_delta_mw >= 0
                    ? "bg-rose-500/15 text-rose-300"
                    : "bg-teal-500/15 text-teal-300"
                }`}
              >
                Peak {peak.peak_delta_mw >= 0 ? "+" : ""}
                {peak.peak_delta_mw.toLocaleString()} MW ({peak.peak_delta_pct >= 0 ? "+" : ""}
                {peak.peak_delta_pct}%)
              </span>
            )}
            {simulating && <span className="text-xs text-slate-400">Updating...</span>}
          </div>
        </div>
      </div>

      {/* Main Probabilistic Fan Chart */}
      <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              {forecast.region_name} — 1–24 Hour Probabilistic Demand Forecast
            </h2>
            <p className="text-xs text-slate-400">
              48h observed load followed by 24h Conformalized Quantile Regression (80% & 90% bands)
            </p>
          </div>
          {tempDeltaF === 0 && (
            <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={showBenchmarks}
                onChange={(e) => setShowBenchmarks(e.target.checked)}
                className="rounded border-slate-700 bg-slate-800 text-sky-500"
              />
              Overlay Actuals & EIA Day-Ahead (DF)
            </label>
          )}
        </div>

        <PlotlyChart
          height={420}
          data={traces}
          layout={{
            xaxis: {
              gridcolor: "#1e293b",
              tickfont: { size: 10.5 },
            },
            yaxis: {
              title: "Electricity Demand (MW)",
              gridcolor: "#1e293b",
              separatethousands: true,
            },
            legend: {
              orientation: "h",
              y: 1.12,
              x: 0,
              font: { size: 11 },
            },
            shapes: originTime
              ? [
                  {
                    type: "line",
                    x0: originTime,
                    x1: originTime,
                    y0: 0,
                    y1: 1,
                    yref: "paper",
                    line: { color: "#64748b", width: 1.5, dash: "dash" },
                  },
                ]
              : [],
            annotations: originTime
              ? [
                  {
                    x: originTime,
                    y: 0.99,
                    yref: "paper",
                    text: "Forecast Origin t₀",
                    showarrow: false,
                    xanchor: "left",
                    font: { color: "#94a3b8", size: 11 },
                    bgcolor: "rgba(15,23,42,0.8)",
                  },
                ]
              : [],
          }}
        />
      </div>

      {/* Peak-Hour SHAP Drivers + Regional Weather Stations */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4 lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-100">
            Peak-Hour TreeSHAP Attribution ({peak.peak_hour_local})
          </h3>
          <p className="mb-3 text-xs text-slate-400">
            Marginal MW contribution of top features pushing the predicted peak above or below regional baseline.
          </p>
          <div className="space-y-2.5">
            {forecast.peak_shap_drivers.map((d) => {
              const pct = Math.min(100, (Math.abs(d.shap_mw) / maxAbsShap) * 100);
              const pos = d.shap_mw >= 0;
              return (
                <div key={d.feature} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">
                      {d.label}{" "}
                      <span className="font-mono text-slate-500">({d.feature_value})</span>
                    </span>
                    <span
                      className={`font-mono font-semibold ${
                        pos ? "text-amber-300" : "text-sky-300"
                      }`}
                    >
                      {pos ? "+" : ""}
                      {d.shap_mw.toLocaleString()} MW
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${pos ? "bg-amber-400/85" : "bg-sky-400/85"}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Population-Weighted Weather Grid
          </h3>
          <p className="mb-3 text-xs text-slate-400">{region.description}</p>
          <div className="space-y-2">
            {region.stations.map((s) => (
              <div
                key={s.code}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-mono font-semibold text-sky-300">{s.code}</span>
                  <span className="ml-2 text-slate-300">{s.name}</span>
                </div>
                <span className="font-mono text-slate-400">{Math.round(s.weight * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
