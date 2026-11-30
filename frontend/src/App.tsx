import React, { useEffect, useState } from "react";
import { Activity, BarChart3, ExternalLink, Radar, Zap } from "lucide-react";
import {
  api,
  type EvaluationResponse,
  type ForecastResponse,
  type MonitoringResponse,
  type RegionSummary,
} from "./api";
import { BenchmarksView } from "./components/BenchmarksView";
import { ForecastView } from "./components/ForecastView";
import { MonitoringView } from "./components/MonitoringView";

type TabId = "forecast" | "benchmarks" | "monitoring";

export default function App() {
  const [regions, setRegions] = useState<RegionSummary[]>([]);
  const [selectedRegion, setSelectedRegion] = useState<string>("DUK");
  const [activeTab, setActiveTab] = useState<TabId>("forecast");
  const [tempDeltaF, setTempDeltaF] = useState<number>(0);

  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [simulating, setSimulating] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getRegions()
      .then((list) => {
        setRegions(list);
        if (list.length > 0 && !list.some((r) => r.region_id === selectedRegion)) {
          setSelectedRegion(list[0].region_id);
        }
      })
      .catch((err: Error) => setError(err.message));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setTempDeltaF(0);

    Promise.all([
      api.getForecast(selectedRegion),
      api.getEvaluation(selectedRegion),
      api.getMonitoring(selectedRegion),
    ])
      .then(([fc, ev, mon]) => {
        if (cancelled) return;
        setForecast(fc);
        setEvaluation(ev);
        setMonitoring(mon);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedRegion]);

  const handleTempDeltaChange = (delta: number) => {
    setTempDeltaF(delta);
    setSimulating(true);
    api
      .postWhatIf(selectedRegion, delta)
      .then((fc) => setForecast(fc))
      .catch((err: Error) => setError(err.message))
      .finally(() => setSimulating(false));
  };

  const currentRegion = regions.find((r) => r.region_id === selectedRegion);

  return (
    <div className="min-h-screen bg-[#070d18] text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-[#070d18]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-sky-400 to-teal-400 text-slate-950 shadow-lg shadow-sky-500/20">
              <Zap className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-50">GridPulse</h1>
                <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-sky-300">
                  {forecast?.data_mode === "live" ? "Live EIA + Weather" : "Demo Snapshot"}
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Probabilistic Electricity Demand Forecasting & Drift Monitor
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {/* Region Switcher */}
            <div className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-1">
              {regions.map((r) => {
                const active = r.region_id === selectedRegion;
                return (
                  <button
                    key={r.region_id}
                    onClick={() => setSelectedRegion(r.region_id)}
                    className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                      active
                        ? "bg-sky-500 text-slate-950 shadow"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    <span>{r.short_name}</span>
                    {r.health_status && (
                      <span
                        className={`h-2 w-2 rounded-full ${
                          r.health_status === "HEALTHY"
                            ? "bg-emerald-400"
                            : r.health_status === "WARNING"
                              ? "bg-amber-400"
                              : "bg-rose-400"
                        }`}
                      />
                    )}
                  </button>
                );
              })}
            </div>

            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-sky-500/60 hover:text-sky-300"
            >
              <span>OpenAPI Docs</span>
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="mx-auto max-w-7xl px-4 sm:px-6">
          <nav className="flex gap-1 border-t border-slate-800/60 pt-1">
            {[
              { id: "forecast" as TabId, label: "Forecast & What-If Simulator", icon: Activity },
              { id: "benchmarks" as TabId, label: "Model Benchmarks & Calibration", icon: BarChart3 },
              { id: "monitoring" as TabId, label: "Drift & Health Monitor", icon: Radar },
            ].map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-xs font-semibold transition ${
                    active
                      ? "border-sky-400 text-sky-300"
                      : "border-transparent text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {error && (
          <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
            {error}
          </div>
        )}

        {loading || !forecast || !evaluation || !monitoring || !currentRegion ? (
          <div className="flex h-72 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/50 text-sm text-slate-400">
            Loading {selectedRegion} probabilistic forecasts & diagnostics...
          </div>
        ) : (
          <>
            {activeTab === "forecast" && (
              <ForecastView
                region={currentRegion}
                forecast={forecast}
                tempDeltaF={tempDeltaF}
                simulating={simulating}
                onTempDeltaChange={handleTempDeltaChange}
              />
            )}
            {activeTab === "benchmarks" && <BenchmarksView evaluation={evaluation} />}
            {activeTab === "monitoring" && <MonitoringView monitoring={monitoring} />}
          </>
        )}
      </main>
    </div>
  );
}
