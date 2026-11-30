import React from "react";
import type { EvaluationResponse } from "../api";
import { PlotlyChart } from "./PlotlyChart";

interface BenchmarksViewProps {
  evaluation: EvaluationResponse;
}

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ evaluation }) => {
  const {
    holdout_benchmarks: benches,
    reliability_raw: relRaw,
    reliability_cqr: relCqr,
    horizon_profile: hp,
    shap_importance: shap,
    temperature_regimes: regimes,
    weather_noise_sensitivity: noise,
  } = evaluation;

  return (
    <div className="space-y-5">
      {/* Model Ladder Table */}
      <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Out-of-Sample Model Ladder — {evaluation.region_name}
            </h2>
            <p className="text-xs text-slate-400">
              Untouched 45-day chronological holdout ({evaluation.holdout_window.start_utc} to{" "}
              {evaluation.holdout_window.end_utc} · {evaluation.holdout_window.n_observations.toLocaleString()} horizon forecasts)
            </p>
          </div>
          <span className="rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-300">
            Model {evaluation.model_version}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2.5 pr-3">Model</th>
                <th className="py-2.5 px-2">Family</th>
                <th className="py-2.5 px-2 text-right">WAPE (%)</th>
                <th className="py-2.5 px-2 text-right">MAE (MW)</th>
                <th className="py-2.5 px-2 text-right">RMSE (MW)</th>
                <th className="py-2.5 px-2 text-right">Skill vs Naive</th>
                <th className="py-2.5 px-2 text-right">Pinball (MW)</th>
                <th className="py-2.5 px-2 text-right">80% Cov</th>
                <th className="py-2.5 px-2 text-right">90% Cov</th>
                <th className="py-2.5 pl-2 text-right">Winkler 90</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {benches.map((b) => {
                const isBest = b.model.includes("CQR");
                return (
                  <tr
                    key={b.model}
                    className={isBest ? "bg-sky-500/10 font-semibold text-slate-50" : "text-slate-300"}
                  >
                    <td className="py-2.5 pr-3">
                      {b.model}
                      {isBest && (
                        <span className="ml-2 rounded bg-teal-500/20 px-1.5 py-0.5 text-[10px] text-teal-300">
                          PROD
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-slate-400">{b.family}</td>
                    <td className="py-2.5 px-2 text-right font-mono">{b.wape_pct.toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-right font-mono">{b.mae_mw.toLocaleString()}</td>
                    <td className="py-2.5 px-2 text-right font-mono">{b.rmse_mw.toLocaleString()}</td>
                    <td className="py-2.5 px-2 text-right font-mono text-teal-300">
                      {b.skill_vs_naive_pct > 0 ? `+${b.skill_vs_naive_pct.toFixed(1)}%` : `${b.skill_vs_naive_pct.toFixed(1)}%`}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono">
                      {b.mean_pinball_mw != null ? b.mean_pinball_mw.toLocaleString() : "—"}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono">
                      {b.coverage_80_pct != null ? `${b.coverage_80_pct.toFixed(1)}%` : "—"}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono">
                      {b.coverage_90_pct != null ? `${b.coverage_90_pct.toFixed(1)}%` : "—"}
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono">
                      {b.winkler_90_mw != null ? b.winkler_90_mw.toLocaleString() : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Calibration & Horizon Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Quantile Reliability: Raw GBDT vs. Split CQR
          </h3>
          <p className="mb-2 text-xs text-slate-400">
            Conformal calibration pulls empirical tail coverage onto the 45° ideal calibration diagonal.
          </p>
          <PlotlyChart
            height={320}
            data={[
              {
                name: "Ideal Calibration",
                x: [0, 100],
                y: [0, 100],
                type: "scatter",
                mode: "lines",
                line: { color: "#64748b", dash: "dash", width: 1.5 },
              },
              {
                name: "LightGBM Quantile (Raw)",
                x: relRaw.map((p) => p.nominal_quantile * 100),
                y: relRaw.map((p) => p.empirical_quantile * 100),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#fb7185", width: 2.2 },
                marker: { size: 7 },
              },
              {
                name: "LightGBM + Split CQR",
                x: relCqr.map((p) => p.nominal_quantile * 100),
                y: relCqr.map((p) => p.empirical_quantile * 100),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#2dd4bf", width: 2.6 },
                marker: { size: 8 },
              },
            ]}
            layout={{
              xaxis: { title: "Nominal Quantile (%)", range: [0, 100], gridcolor: "#1e293b" },
              yaxis: { title: "Empirical Coverage (%)", range: [0, 100], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: 1.14, x: 0 },
            }}
          />
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Error & 90% Coverage Across Horizons (1–24h)
          </h3>
          <p className="mb-2 text-xs text-slate-400">
            Horizon-bucketed CQR maintains stable empirical coverage even as point error grows with lead time.
          </p>
          <PlotlyChart
            height={320}
            data={[
              {
                name: "WAPE (%)",
                x: hp.map((p) => p.horizon),
                y: hp.map((p) => p.wape_pct),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#38bdf8", width: 2.3 },
                yaxis: "y",
              },
              {
                name: "90% Coverage (%)",
                x: hp.map((p) => p.horizon),
                y: hp.map((p) => p.coverage_90_pct),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#2dd4bf", width: 2.1, dash: "dot" },
                yaxis: "y2",
              },
            ]}
            layout={{
              xaxis: { title: "Forecast Horizon (Hours)", dtick: 4, gridcolor: "#1e293b" },
              yaxis: { title: "WAPE (%)", gridcolor: "#1e293b" },
              yaxis2: {
                title: "90% Coverage (%)",
                overlaying: "y",
                side: "right",
                range: [70, 102],
                showgrid: false,
              },
              legend: { orientation: "h", y: 1.14, x: 0 },
            }}
          />
        </div>
      </div>

      {/* Global SHAP + Error Slices & Weather Sensitivity */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
          <h3 className="text-sm font-semibold text-slate-100">
            Global TreeSHAP Feature Importance (MW)
          </h3>
          <PlotlyChart
            height={310}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: [...shap.slice(0, 10)].reverse().map((s) => s.label),
                x: [...shap.slice(0, 10)].reverse().map((s) => s.mean_abs_shap_mw),
                marker: { color: "#38bdf8" },
                hovertemplate: "%{x:,.1f} MW<extra></extra>",
              },
            ]}
            layout={{
              margin: { t: 14, r: 20, b: 40, l: 175 },
              xaxis: { title: "Mean |SHAP| Impact (MW)", gridcolor: "#1e293b" },
              yaxis: { automargin: true },
            }}
          />
        </div>

        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
            <h3 className="mb-2 text-sm font-semibold text-slate-100">
              Error Breakdown by Temperature Regime
            </h3>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5">Regime</th>
                  <th className="py-1.5 text-right">Hours</th>
                  <th className="py-1.5 text-right">WAPE</th>
                  <th className="py-1.5 text-right">90% Cov</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {regimes.map((r) => (
                  <tr key={r.regime} className="text-slate-300">
                    <td className="py-1.5">{r.regime}</td>
                    <td className="py-1.5 text-right font-mono">{r.n_samples}</td>
                    <td className="py-1.5 text-right font-mono">{r.wape_pct.toFixed(2)}%</td>
                    <td className="py-1.5 text-right font-mono text-teal-300">
                      {r.coverage_90_pct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 p-4">
            <h3 className="mb-1 text-sm font-semibold text-slate-100">
              NWP Weather Forecast Error Sensitivity
            </h3>
            <p className="mb-2 text-xs text-slate-400">
              Simulated degradation when operational 24h weather forecasts deviate from actual temperature.
            </p>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5">Weather Noise (σ)</th>
                  <th className="py-1.5 text-right">MAE (MW)</th>
                  <th className="py-1.5 text-right">WAPE (%)</th>
                  <th className="py-1.5 text-right">90% Cov</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {noise.map((n) => (
                  <tr key={n.temp_noise_sigma_f} className="text-slate-300">
                    <td className="py-1.5 font-mono">±{n.temp_noise_sigma_f.toFixed(1)}°F</td>
                    <td className="py-1.5 text-right font-mono">{n.mae_mw.toLocaleString()}</td>
                    <td className="py-1.5 text-right font-mono">{n.wape_pct.toFixed(2)}%</td>
                    <td className="py-1.5 text-right font-mono">{n.coverage_90_pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
