"""Statistical feature drift (PSI, KS), rolling calibration monitoring, and retrain triggers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from gridpulse.config import MonitoringThresholds, RegionConfig
from gridpulse.features.pipeline import DRIFT_MONITOR_FEATURES, build_supervised_dataset
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel
from gridpulse.modeling.metrics import interval_coverage, mae, wape

HealthStatus = Literal["HEALTHY", "WARNING", "RETRAIN_RECOMMENDED"]


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using reference quantile bin edges."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 10 or len(act) < 10:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, round(psi, 4))


def _seasonal_reference_mask(
    ref_doy: np.ndarray,
    target_doy: float,
    half_window_days: int = 35,
) -> np.ndarray:
    """Circular day-of-year mask matching the same calendar season (±half_window_days)."""
    diff = np.abs(ref_doy - target_doy)
    circular_diff = np.minimum(diff, 365.25 - diff)
    return circular_diff <= float(half_window_days)


def compute_feature_drift(
    reference_stats: dict[str, list[float]],
    recent_df: pd.DataFrame,
    thresholds: MonitoringThresholds,
    seasonal_half_window_days: int = 35,
) -> list[dict[str, Any]]:
    """Compare recent inference features against seasonally-matched training reference samples.

    Matching by day-of-year (±35 days) prevents false-positive drift alarms driven by normal
    calendar transitions (e.g., comparing October weather against an annual summer+winter pool).
    """
    seasonal_mask: np.ndarray | None = None
    if "_doy" in reference_stats and "target_time_utc" in recent_df.columns:
        ref_doy = np.asarray(reference_stats["_doy"], dtype=float)
        recent_doy = float(
            np.median(pd.to_datetime(recent_df["target_time_utc"], utc=True).dt.dayofyear)
        )
        candidate_mask = _seasonal_reference_mask(ref_doy, recent_doy, seasonal_half_window_days)
        if int(np.sum(candidate_mask)) >= 80:
            seasonal_mask = candidate_mask

    results: list[dict[str, Any]] = []
    for feat in DRIFT_MONITOR_FEATURES:
        if feat not in reference_stats or feat not in recent_df.columns:
            continue
        ref_vals = np.asarray(reference_stats[feat], dtype=float)
        if seasonal_mask is not None and len(seasonal_mask) == len(ref_vals):
            ref_vals = ref_vals[seasonal_mask]
        rec_vals = recent_df[feat].to_numpy(dtype=float)
        ref_vals = ref_vals[np.isfinite(ref_vals)]
        rec_vals = rec_vals[np.isfinite(rec_vals)]
        if len(ref_vals) < 10 or len(rec_vals) < 10:
            continue

        psi = compute_psi(ref_vals, rec_vals)
        ks_res = stats.ks_2samp(ref_vals, rec_vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        if psi >= thresholds.psi_critical:
            status = "CRITICAL"
        elif psi >= thresholds.psi_warning:
            status = "WARNING"
        else:
            status = "OK"

        ref_mean = float(np.mean(ref_vals))
        rec_mean = float(np.mean(rec_vals))
        results.append(
            {
                "feature": feat,
                "psi": psi,
                "ks_statistic": round(ks_stat, 4),
                "ks_pvalue": round(ks_pval, 5),
                "reference_mean": round(ref_mean, 2),
                "recent_mean": round(rec_mean, 2),
                "mean_shift": round(rec_mean - ref_mean, 2),
                "status": status,
            }
        )
    return results


def evaluate_health_policy(
    feature_drift: list[dict[str, Any]],
    recent_wape_pct: float,
    baseline_wape_pct: float,
    recent_cov90_pct: float,
    recent_cov80_pct: float,
    thresholds: MonitoringThresholds,
) -> tuple[HealthStatus, list[str]]:
    """Apply explicit production retraining rules across feature drift and calibration."""
    reasons: list[str] = []
    critical = False
    warning = False

    for fd in feature_drift:
        psi = float(fd["psi"])
        if psi >= thresholds.psi_critical:
            critical = True
            reasons.append(
                f"Critical feature drift on `{fd['feature']}` (PSI={psi:.3f} >= {thresholds.psi_critical:.2f})."
            )
        elif psi >= thresholds.psi_warning:
            warning = True
            reasons.append(
                f"Moderate feature drift on `{fd['feature']}` (PSI={psi:.3f} >= {thresholds.psi_warning:.2f})."
            )

    wape_ratio = recent_wape_pct / max(baseline_wape_pct, 0.1)
    if wape_ratio >= thresholds.wape_degradation_ratio:
        critical = True
        reasons.append(
            f"Rolling WAPE degraded to {recent_wape_pct:.2f}% ({wape_ratio:.2f}x holdout baseline {baseline_wape_pct:.2f}%)."
        )
    elif wape_ratio >= 1.20:
        warning = True
        reasons.append(
            f"Rolling WAPE elevated at {recent_wape_pct:.2f}% ({wape_ratio:.2f}x holdout baseline {baseline_wape_pct:.2f}%)."
        )

    if recent_cov90_pct < thresholds.min_coverage_90 * 100.0:
        critical = True
        reasons.append(
            f"90% interval coverage dropped to {recent_cov90_pct:.1f}% (floor {thresholds.min_coverage_90 * 100:.0f}%)."
        )
    elif recent_cov80_pct < thresholds.min_coverage_80 * 100.0:
        warning = True
        reasons.append(
            f"80% interval coverage slipped to {recent_cov80_pct:.1f}% (floor {thresholds.min_coverage_80 * 100:.0f}%)."
        )

    if critical:
        return "RETRAIN_RECOMMENDED", reasons
    if warning:
        return "WARNING", reasons
    return "HEALTHY", [
        "All seasonally-matched drift, rolling WAPE, and conformal coverage checks are within target tolerances."
    ]


def generate_monitoring_report(
    region: RegionConfig,
    panel: pd.DataFrame,
    model: LightGBMCQRModel,
    reference_stats: dict[str, list[float]],
    baseline_wape_pct: float,
    lookback_days: int = 21,
    drift_window_days: int = 10,
) -> dict[str, Any]:
    """Compute end-to-end drift and rolling performance monitoring report for a region."""
    tail_hours = (lookback_days + 16) * 24
    recent_panel = panel.sort_values("timestamp_utc").tail(tail_hours).reset_index(drop=True)
    sup = build_supervised_dataset(recent_panel, region=region, origin_stride_hours=24)

    preds = model.predict_quantiles(sup, apply_cqr=True)
    sup = sup.copy()
    sup["p05"] = preds[0.05]
    sup["p10"] = preds[0.10]
    sup["p50"] = preds[0.50]
    sup["p90"] = preds[0.90]
    sup["p95"] = preds[0.95]
    sup["origin_date"] = pd.to_datetime(sup["origin_time_utc"], utc=True).dt.strftime("%Y-%m-%d")

    daily_rows: list[dict[str, Any]] = []
    for day, grp in sup.groupby("origin_date", sort=True):
        y = grp["target_demand_mw"].to_numpy(dtype=float)
        daily_rows.append(
            {
                "date": str(day),
                "mae_mw": round(mae(y, grp["p50"].to_numpy(dtype=float)), 1),
                "wape_pct": round(wape(y, grp["p50"].to_numpy(dtype=float)) * 100.0, 2),
                "coverage_80_pct": round(
                    interval_coverage(
                        y, grp["p10"].to_numpy(dtype=float), grp["p90"].to_numpy(dtype=float)
                    )
                    * 100.0,
                    1,
                ),
                "coverage_90_pct": round(
                    interval_coverage(
                        y, grp["p05"].to_numpy(dtype=float), grp["p95"].to_numpy(dtype=float)
                    )
                    * 100.0,
                    1,
                ),
                "mean_temp_f": round(float(grp["temp_f"].mean()), 1),
            }
        )

    cutoff = sup["origin_time_utc"].max() - pd.Timedelta(days=drift_window_days)
    recent_sup = sup[sup["origin_time_utc"] >= cutoff]
    y_rec = recent_sup["target_demand_mw"].to_numpy(dtype=float)

    recent_wape_pct = round(wape(y_rec, recent_sup["p50"].to_numpy(dtype=float)) * 100.0, 2)
    recent_mae_mw = round(mae(y_rec, recent_sup["p50"].to_numpy(dtype=float)), 1)
    recent_cov80_pct = round(
        interval_coverage(
            y_rec,
            recent_sup["p10"].to_numpy(dtype=float),
            recent_sup["p90"].to_numpy(dtype=float),
        )
        * 100.0,
        1,
    )
    recent_cov90_pct = round(
        interval_coverage(
            y_rec,
            recent_sup["p05"].to_numpy(dtype=float),
            recent_sup["p95"].to_numpy(dtype=float),
        )
        * 100.0,
        1,
    )

    feature_drift = compute_feature_drift(reference_stats, recent_sup, region.monitoring)
    status, reasons = evaluate_health_policy(
        feature_drift=feature_drift,
        recent_wape_pct=recent_wape_pct,
        baseline_wape_pct=baseline_wape_pct,
        recent_cov90_pct=recent_cov90_pct,
        recent_cov80_pct=recent_cov80_pct,
        thresholds=region.monitoring,
    )

    return {
        "region_id": region.region_id,
        "region_name": region.name,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "window_days": drift_window_days,
        "health_status": status,
        "reasons": reasons,
        "summary": {
            "recent_wape_pct": recent_wape_pct,
            "baseline_wape_pct": round(baseline_wape_pct, 2),
            "wape_ratio": round(recent_wape_pct / max(baseline_wape_pct, 0.1), 2),
            "recent_mae_mw": recent_mae_mw,
            "recent_coverage_80_pct": recent_cov80_pct,
            "recent_coverage_90_pct": recent_cov90_pct,
            "max_psi": max((float(fd["psi"]) for fd in feature_drift), default=0.0),
        },
        "thresholds": region.monitoring.model_dump(),
        "feature_drift": feature_drift,
        "rolling_performance": daily_rows,
    }


def save_monitoring_report(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
