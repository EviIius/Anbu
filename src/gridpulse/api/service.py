"""Inference, What-If scenario simulation, and artifact serving engine."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from gridpulse.api.schemas import (
    ForecastPoint,
    ForecastResponse,
    HistoryPoint,
    PeakSummary,
    RegionSummary,
    ShapDriver,
    StationInfo,
)
from gridpulse.config import RegionConfig, Settings, get_region, get_settings, load_regions
from gridpulse.features.pipeline import build_inference_features
from gridpulse.modeling.explain import explain_forecast_row
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel
from gridpulse.storage import GridPulseStore


class GridPulseService:
    """In-memory cached model & telemetry service backing FastAPI endpoints."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store = GridPulseStore(self.settings)
        self._bundles: dict[str, dict[str, Any]] = {}
        self._evaluations: dict[str, dict[str, Any]] = {}
        self._monitoring: dict[str, dict[str, Any]] = {}
        self._panels: dict[str, pd.DataFrame] = {}

    def load_all(self) -> list[str]:
        """Preload available model bundles and artifacts for all configured regions."""
        loaded: list[str] = []
        for rid in load_regions():
            if self._bundle_path(rid).exists():
                self._get_bundle(rid)
                loaded.append(rid)
        return loaded

    def _bundle_path(self, region_id: str):
        return (
            self.settings.resolved_artifacts_dir / "models" / f"{region_id.lower()}_bundle.joblib"
        )

    def _eval_path(self, region_id: str):
        return (
            self.settings.resolved_artifacts_dir
            / "evaluations"
            / f"{region_id.lower()}_evaluation.json"
        )

    def _monitoring_path(self, region_id: str):
        return (
            self.settings.resolved_artifacts_dir
            / "monitoring"
            / f"{region_id.lower()}_monitoring.json"
        )

    def _get_bundle(self, region_id: str) -> dict[str, Any]:
        rid = region_id.upper()
        if rid not in self._bundles:
            path = self._bundle_path(rid)
            if not path.exists():
                raise FileNotFoundError(
                    f"Trained model bundle not found for region '{rid}' at {path}. "
                    "Run `make demo` or `gridpulse train`."
                )
            self._bundles[rid] = joblib.load(path)
        return self._bundles[rid]

    def _get_panel(self, region_id: str) -> pd.DataFrame:
        rid = region_id.upper()
        if rid not in self._panels:
            self._panels[rid] = self.store.load_panel(rid, mode=self.settings.data_mode)
        return self._panels[rid]

    def get_evaluation(self, region_id: str) -> dict[str, Any]:
        rid = region_id.upper()
        if rid not in self._evaluations:
            path = self._eval_path(rid)
            if not path.exists():
                raise FileNotFoundError(f"Evaluation artifact not found for '{rid}'.")
            self._evaluations[rid] = json.loads(path.read_text(encoding="utf-8"))
        return self._evaluations[rid]

    def get_monitoring(self, region_id: str) -> dict[str, Any]:
        rid = region_id.upper()
        if rid not in self._monitoring:
            path = self._monitoring_path(rid)
            if not path.exists():
                raise FileNotFoundError(f"Monitoring artifact not found for '{rid}'.")
            self._monitoring[rid] = json.loads(path.read_text(encoding="utf-8"))
        return self._monitoring[rid]

    def list_regions(self) -> list[RegionSummary]:
        summaries: list[RegionSummary] = []
        for rid, cfg in load_regions().items():
            model_version: str | None = None
            wape_pct: float | None = None
            cov90_pct: float | None = None
            health_status: str | None = None
            data_summary: dict[str, Any] = {}

            if self._bundle_path(rid).exists():
                b = self._get_bundle(rid)
                model_version = str(b.get("model_version", ""))
                wape_pct = float(b["holdout_wape_pct"])
                cov90_pct = float(b["holdout_coverage_90_pct"])
            if self._monitoring_path(rid).exists():
                mon = self.get_monitoring(rid)
                health_status = str(mon.get("health_status", ""))
            try:
                data_summary = self.store.query_panel_summary(rid, mode=self.settings.data_mode)
            except Exception:
                data_summary = {}

            summaries.append(
                RegionSummary(
                    region_id=cfg.region_id,
                    name=cfg.name,
                    short_name=cfg.short_name,
                    timezone=cfg.timezone,
                    description=cfg.description,
                    stations=[
                        StationInfo(
                            code=s.code,
                            name=s.name,
                            weight=s.weight,
                            lat=s.lat,
                            lon=s.lon,
                        )
                        for s in cfg.stations
                    ],
                    model_version=model_version,
                    holdout_wape_pct=wape_pct,
                    holdout_coverage_90_pct=cov90_pct,
                    health_status=health_status,
                    data_summary=data_summary,
                )
            )
        return summaries

    def _run_forecast_window(
        self,
        region: RegionConfig,
        model: LightGBMCQRModel,
        history_panel: pd.DataFrame,
        future_frame: pd.DataFrame,
        temp_delta_f: float,
    ) -> tuple[pd.DataFrame, dict[float, np.ndarray]]:
        feats = build_inference_features(
            history_panel=history_panel,
            future_weather=future_frame,
            region=region,
            temp_delta_f=temp_delta_f,
        )
        preds = model.predict_quantiles(feats, apply_cqr=True)
        return feats, preds

    def forecast_24h(self, region_id: str, temp_delta_f: float = 0.0) -> ForecastResponse:
        """Produce 48h history + 24h calibrated probabilistic forecast with optional temperature shock."""
        region = get_region(region_id)
        bundle = self._get_bundle(region.region_id)
        model: LightGBMCQRModel = bundle["model"]
        panel = self._get_panel(region.region_id)

        # Hold back the final 24h as the evaluation/live forecast horizon so both
        # forecast fan charts and realized actuals/EIA benchmark can be inspected together.
        history_panel = panel.iloc[:-24].reset_index(drop=True)
        future_frame = panel.iloc[-24:].reset_index(drop=True)

        base_feats, base_preds = self._run_forecast_window(
            region, model, history_panel, future_frame, temp_delta_f=0.0
        )
        if abs(temp_delta_f) > 1e-9:
            feats, preds = self._run_forecast_window(
                region, model, history_panel, future_frame, temp_delta_f=temp_delta_f
            )
        else:
            feats, preds = base_feats, base_preds

        origin_ts = pd.Timestamp(history_panel["timestamp_utc"].iloc[-1])
        origin_local = origin_ts.tz_convert(region.timezone)

        # Recent 48h history for continuity context
        hist_tail = history_panel.iloc[-48:].copy()
        hist_local = pd.to_datetime(hist_tail["timestamp_utc"], utc=True).dt.tz_convert(
            region.timezone
        )
        history_points = [
            HistoryPoint(
                timestamp_utc=pd.Timestamp(row.timestamp_utc).isoformat(),
                timestamp_local=hist_local.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                demand_mw=round(float(row.demand_mw), 1),
                temp_f=round(float(row.temp_f), 1),
            )
            for idx, row in enumerate(hist_tail.itertuples(index=False))
        ]

        fut_local = pd.to_datetime(future_frame["timestamp_utc"], utc=True).dt.tz_convert(
            region.timezone
        )
        forecast_points: list[ForecastPoint] = []
        for idx in range(24):
            actual_val = (
                None
                if abs(temp_delta_f) > 1e-9
                else round(float(future_frame["demand_mw"].iloc[idx]), 1)
            )
            eia_raw = (
                future_frame["eia_forecast_mw"].iloc[idx]
                if "eia_forecast_mw" in future_frame.columns
                else np.nan
            )
            eia_val = (
                None if (pd.isna(eia_raw) or abs(temp_delta_f) > 1e-9) else round(float(eia_raw), 1)
            )
            forecast_points.append(
                ForecastPoint(
                    timestamp_utc=pd.Timestamp(future_frame["timestamp_utc"].iloc[idx]).isoformat(),
                    timestamp_local=fut_local.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                    horizon=idx + 1,
                    p05_mw=round(float(preds[0.05][idx]), 1),
                    p10_mw=round(float(preds[0.10][idx]), 1),
                    p50_mw=round(float(preds[0.50][idx]), 1),
                    p90_mw=round(float(preds[0.90][idx]), 1),
                    p95_mw=round(float(preds[0.95][idx]), 1),
                    actual_mw=actual_val,
                    eia_forecast_mw=eia_val,
                    temp_f=round(float(feats["temp_f"].iloc[idx]), 1),
                    cdd=round(float(feats["cdd"].iloc[idx]), 1),
                    hdd=round(float(feats["hdd"].iloc[idx]), 1),
                )
            )

        peak_idx = int(np.argmax(preds[0.50]))
        peak_p50 = float(preds[0.50][peak_idx])
        peak_p95 = float(preds[0.95][peak_idx])
        base_peak_p50 = float(np.max(base_preds[0.50]))
        peak_delta_mw = peak_p50 - base_peak_p50
        peak_delta_pct = (peak_delta_mw / max(base_peak_p50, 1.0)) * 100.0
        avg_width_90 = float(np.mean(preds[0.95] - preds[0.05]))

        shap_raw = explain_forecast_row(model, feats.iloc[[peak_idx]], top_k=6)
        shap_drivers = [
            ShapDriver(
                feature=str(d["feature"]),
                label=str(d["label"]),
                feature_value=float(d["feature_value"]),
                shap_mw=float(d["shap_mw"]),
            )
            for d in shap_raw
        ]

        return ForecastResponse(
            region_id=region.region_id,
            region_name=region.name,
            timezone=region.timezone,
            model_version=str(bundle.get("model_version", "v1")),
            data_mode=str(bundle.get("data_mode", self.settings.data_mode)),
            origin_time_utc=origin_ts.isoformat(),
            origin_time_local=origin_local.strftime("%Y-%m-%d %H:%M %Z"),
            temp_delta_f=round(float(temp_delta_f), 1),
            peak_summary=PeakSummary(
                peak_p50_mw=round(peak_p50, 1),
                peak_p95_mw=round(peak_p95, 1),
                peak_hour_local=fut_local.iloc[peak_idx].strftime("%b %d, %I:%M %p"),
                peak_temp_f=round(float(feats["temp_f"].iloc[peak_idx]), 1),
                baseline_peak_p50_mw=round(base_peak_p50, 1),
                peak_delta_mw=round(peak_delta_mw, 1),
                peak_delta_pct=round(peak_delta_pct, 2),
                avg_interval_90_width_mw=round(avg_width_90, 1),
            ),
            peak_shap_drivers=shap_drivers,
            history_48h=history_points,
            forecast_24h=forecast_points,
        )
