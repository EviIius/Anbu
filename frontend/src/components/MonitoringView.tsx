import React from "react";
import { AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import type { MonitoringResponse } from "../api";
import { PlotlyChart } from "./PlotlyChart";

interface MonitoringViewProps {
  monitoring: MonitoringResponse;
}

export const MonitoringView: React.FC<MonitoringViewProps> = ({ monitoring }) => {
  const { health_status: status, summary, reasons, feature_drift: drift, rolling_performance: perf, thresholds } =
    monitoring;

  const statusConfig = {
    HEALTHY: {
      border: "border-emerald-500/40 bg-emerald-500/10",
      text: "text-emerald-300",
      icon: <CheckCircle2 className="h-5 w-5 text-emerald-400" />,
      label: "HEALTHY — Operating Within Calibration Tolerances",
    },
    WARNING: {
      border: "border-amber-500/40 bg-amber-500/10",
      text: "text-amber-300",
      icon: <AlertTriangle className="h-5 w-5 text-amber-400" />,
      label: "WARNING — Distribution Shift Detected (Watch Closely)",
    },
    RETRAIN_RECOMMENDED: {
      border: "border-rose-500/40 bg-rose-500/10",
      text: "text-rose-300",
      icon: <RefreshCw className="h-5 w-5 text-rose-400" />,
      label: "RETRAIN RECOMMENDED — Drift or Coverage Threshold Breached",
    },
  }[status];

  const dates = perf.map((d) => d.date);

  return (
    <div className="space-y-5">
      {/* Status Banner */}
      <div className={`rounded-xl border p-4 ${statusConfig.border}`}>
        <div className="flex items-start gap-3">
          <div className="mt-0.5">{statusConfig.icon}</div>
          <div className="space-y-1">
            <div className={`text-sm font-bold tracking-wide ${statusConfig.text}`}>
              {monitoring.region_id} · {statusConfig.label}
            </div>
            <ul className="list-disc pl-4 text-xs text-slate-200 space-y-0.5">
              {reasons.map((r, i) => (
                <li key={i}>{r}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* Monitoring KPI Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="text-xs text-slate-400">Recent {monitoring.window_days}d WAPE</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
            {summary.recent_wape_pct.toFixed(2)}%
          </div>
          <div className="text-xs text-slate-400">
            Baseline: {summary.baseline_wape_pct.toFixed(2)}% ({summary.wape_ratio.toFixed(2)}x)
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="text-xs text-slate-400">Recent 90% Coverage</div>
          <div className="mt-1 font-mono text-2xl font-bold text-teal-300">
            {summary.recent_coverage_90_pct.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-400">
            Floor: {(thresholds.min_coverage_90 * 100).toFixed(0)}%
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="text-xs text-slate-400">Recent 80% Coverage</div>
          <div className="mt-1 font-mono text-2xl font-bold text-sky-300">
            {summary.recent_coverage_80_pct.toFixed(1)}%
          </div>
          <div className="text-xs text-slate-400">
            Floor: {(thresholds.min_coverage_80 * 100).toFixed(0)}%
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="text-xs text-slate-400">Max Feature PSI</div>
          <div
            className={`mt-1 font-mono text-2xl font-bold ${
              summary.max_psi >= thresholds.psi_critical
                ? "text-rose-400"
                : summary.max_psi >= thresholds.psi_warning
                  ? "text-amber-300"
                  : "text-emerald-300"
            }`}
          >
            {summary.max_psi.toFixed(3)}
          </div>
          <div className="text-xs text-slate-400">
            Warn {thresholds.psi_warning} · Crit {thresholds.psi_critical}
          </div>
        </div>
      </div>

      {/* Rolling Performance Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-100">
            Daily Rolling WAPE (%) vs. Retrain Trigger
          </h3>
          <PlotlyChart
            height={300}
            data={[
              {
                name: "Daily WAPE (%)",
                x: dates,
                y: perf.map((d) => d.wape_pct),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#38bdf8", width: 2.3 },
              },
              {
                name: "Holdout Baseline",
                x: dates,
                y: dates.map(() => summary.baseline_wape_pct),
                type: "scatter",
                mode: "lines",
                line: { color: "#94a3b8", dash: "dot", width: 1.5 },
              },
              {
                name: "Retrain Alert Threshold",
                x: dates,
                y: dates.map(() => +(summary.baseline_wape_pct * thresholds.wape_degradation_ratio).toFixed(2)),
                type: "scatter",
                mode: "lines",
                line: { color: "#fb7185", dash: "dash", width: 1.5 },
              },
            ]}
            layout={{
              xaxis: { gridcolor: "#1e293b" },
              yaxis: { title: "WAPE (%)", gridcolor: "#1e293b" },
              legend: { orientation: "h", y: 1.15, x: 0 },
            }}
          />
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <h3 className="mb-2 text-sm font-semibold text-slate-100">
            Daily Empirical 90% Interval Coverage (%)
          </h3>
          <PlotlyChart
            height={300}
            data={[
              {
                name: "90% Coverage",
                x: dates,
                y: perf.map((d) => d.coverage_90_pct),
                type: "scatter",
                mode: "lines+markers",
                line: { color: "#2dd4bf", width: 2.3 },
              },
              {
                name: "Nominal 90%",
                x: dates,
                y: dates.map(() => 90),
                type: "scatter",
                mode: "lines",
                line: { color: "#94a3b8", dash: "dot", width: 1.5 },
              },
              {
                name: "Alert Floor",
                x: dates,
                y: dates.map(() => thresholds.min_coverage_90 * 100),
                type: "scatter",
                mode: "lines",
                line: { color: "#fb7185", dash: "dash", width: 1.5 },
              },
            ]}
            layout={{
              xaxis: { gridcolor: "#1e293b" },
              yaxis: { title: "Coverage (%)", range: [60, 103], gridcolor: "#1e293b" },
              legend: { orientation: "h", y: 1.15, x: 0 },
            }}
          />
        </div>
      </div>

      {/* Feature Drift Diagnostics Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
        <h3 className="mb-1 text-sm font-semibold text-slate-100">
          Covariate Distribution Drift (PSI & Two-Sample KS Test)
        </h3>
        <p className="mb-3 text-xs text-slate-400">
          Compares the recent {monitoring.window_days}-day inference window against the training reference distribution.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-3">Feature</th>
                <th className="py-2 px-2 text-right">PSI</th>
                <th className="py-2 px-2 text-right">KS Stat</th>
                <th className="py-2 px-2 text-right">KS p-val</th>
                <th className="py-2 px-2 text-right">Ref Mean</th>
                <th className="py-2 px-2 text-right">Recent Mean</th>
                <th className="py-2 px-2 text-right">Shift</th>
                <th className="py-2 pl-2 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {drift.map((d) => (
                <tr key={d.feature} className="text-slate-300">
                  <td className="py-2 pr-3 font-mono text-slate-100">{d.feature}</td>
                  <td className="py-2 px-2 text-right font-mono font-semibold">{d.psi.toFixed(3)}</td>
                  <td className="py-2 px-2 text-right font-mono">{d.ks_statistic.toFixed(3)}</td>
                  <td className="py-2 px-2 text-right font-mono">{d.ks_pvalue.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right font-mono">{d.reference_mean.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right font-mono">{d.recent_mean.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right font-mono">
                    {d.mean_shift >= 0 ? `+${d.mean_shift.toLocaleString()}` : d.mean_shift.toLocaleString()}
                  </td>
                  <td className="py-2 pl-2 text-right">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                        d.status === "CRITICAL"
                          ? "bg-rose-500/20 text-rose-300"
                          : d.status === "WARNING"
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-emerald-500/20 text-emerald-300"
                      }`}
                    >
                      {d.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
