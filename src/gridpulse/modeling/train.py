"""End-to-end training, rolling-origin CV, MLflow experiment tracking, and artifact export."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from gridpulse.config import RegionConfig, Settings, get_settings
from gridpulse.features.pipeline import (
    DRIFT_MONITOR_FEATURES,
    FEATURE_COLUMNS,
    build_supervised_dataset,
)
from gridpulse.modeling.baselines import (
    RidgeSplineModel,
    SarimaxBenchmarkModel,
    SeasonalNaiveModel,
)
from gridpulse.modeling.cv import make_rolling_origin_splits
from gridpulse.modeling.explain import compute_global_shap_importance
from gridpulse.modeling.lgbm_cqr import (
    DEFAULT_LGBM_PARAMS,
    LightGBMCQRModel,
    tune_lgbm_hyperparameters,
)
from gridpulse.modeling.metrics import (
    calibration_reliability_curve,
    evaluate_probabilistic_forecast,
    interval_coverage,
    mae,
    mean_interval_width,
    wape,
)
from gridpulse.storage import DataMode, GridPulseStore

logger = logging.getLogger(__name__)


def _extract_reference_stats(df: pd.DataFrame, max_samples: int = 6000) -> dict[str, list[float]]:
    """Store reference feature samples + day-of-year for seasonally-matched PSI/KS drift checks."""
    sample = df if len(df) <= max_samples else df.sample(n=max_samples, random_state=42)
    stats: dict[str, list[float]] = {
        feat: [round(float(v), 3) for v in sample[feat].to_numpy(dtype=float)]
        for feat in DRIFT_MONITOR_FEATURES
        if feat in sample.columns
    }
    if "target_time_utc" in sample.columns:
        stats["_doy"] = [
            float(d)
            for d in pd.to_datetime(sample["target_time_utc"], utc=True).dt.dayofyear.to_numpy()
        ]
    return stats


def _compute_horizon_slices(
    eval_df: pd.DataFrame,
    preds_by_q: dict[float, np.ndarray],
) -> list[dict[str, float]]:
    y_all = eval_df["target_demand_mw"].to_numpy(dtype=float)
    horizons = eval_df["horizon"].to_numpy(dtype=int)
    rows: list[dict[str, float]] = []
    for h in range(1, 25):
        mask = horizons == h
        if not np.any(mask):
            continue
        yh = y_all[mask]
        rows.append(
            {
                "horizon": float(h),
                "mae_mw": round(mae(yh, preds_by_q[0.50][mask]), 1),
                "wape_pct": round(wape(yh, preds_by_q[0.50][mask]) * 100.0, 2),
                "coverage_90_pct": round(
                    interval_coverage(yh, preds_by_q[0.05][mask], preds_by_q[0.95][mask]) * 100.0,
                    1,
                ),
                "width_90_mw": round(
                    mean_interval_width(preds_by_q[0.05][mask], preds_by_q[0.95][mask]), 1
                ),
            }
        )
    return rows


def _compute_temperature_regime_slices(
    eval_df: pd.DataFrame,
    preds_by_q: dict[float, np.ndarray],
) -> list[dict[str, Any]]:
    temp = eval_df["temp_f"].to_numpy(dtype=float)
    y = eval_df["target_demand_mw"].to_numpy(dtype=float)
    regimes = [
        ("Cold (<45°F)", temp < 45.0),
        ("Cool (45–60°F)", (temp >= 45.0) & (temp < 60.0)),
        ("Mild (60–75°F)", (temp >= 60.0) & (temp < 75.0)),
        ("Warm (75–85°F)", (temp >= 75.0) & (temp < 85.0)),
        ("Hot (≥85°F)", temp >= 85.0),
    ]
    out: list[dict[str, Any]] = []
    for label, mask in regimes:
        n = int(np.sum(mask))
        if n < 12:
            continue
        out.append(
            {
                "regime": label,
                "n_samples": n,
                "mae_mw": round(mae(y[mask], preds_by_q[0.50][mask]), 1),
                "wape_pct": round(wape(y[mask], preds_by_q[0.50][mask]) * 100.0, 2),
                "coverage_90_pct": round(
                    interval_coverage(y[mask], preds_by_q[0.05][mask], preds_by_q[0.95][mask])
                    * 100.0,
                    1,
                ),
            }
        )
    return out


def _compute_weather_noise_sensitivity(
    model: LightGBMCQRModel,
    eval_df: pd.DataFrame,
    noise_levels_f: tuple[float, ...] = (0.0, 1.5, 3.0),
) -> list[dict[str, float]]:
    """Quantify operational accuracy under simulated NWP temperature forecast error."""
    y = eval_df["target_demand_mw"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    results: list[dict[str, float]] = []
    for sigma in noise_levels_f:
        df_pert = eval_df.copy()
        if sigma > 0.0:
            # Horizon-scaled weather forecast noise (smaller at 1h, full sigma at 24h)
            h_scale = np.sqrt(df_pert["horizon"].to_numpy(dtype=float) / 24.0)
            eps = rng.normal(0.0, sigma, size=len(df_pert)) * h_scale
            t_new = df_pert["temp_f"].to_numpy(dtype=float) + eps
            cdd = np.maximum(t_new - 65.0, 0.0)
            hdd = np.maximum(65.0 - t_new, 0.0)
            hour_local = df_pert["hour_local"].to_numpy(dtype=float)
            df_pert["temp_f"] = t_new
            df_pert["apparent_temp_f"] = df_pert["apparent_temp_f"].to_numpy(dtype=float) + eps
            df_pert["cdd"] = cdd
            df_pert["hdd"] = hdd
            df_pert["cdd_sq"] = cdd**2
            df_pert["hdd_sq"] = hdd**2
            df_pert["heat_stress_index"] = cdd * (
                df_pert["humidity_pct"].to_numpy(dtype=float) / 100.0
            )
            df_pert["cdd_x_hour_peak"] = cdd * np.exp(-0.5 * ((hour_local - 16.5) / 4.0) ** 2)
            df_pert["hdd_x_hour_morning"] = hdd * np.exp(-0.5 * ((hour_local - 7.5) / 3.5) ** 2)

        preds = model.predict_quantiles(df_pert, apply_cqr=True)
        results.append(
            {
                "temp_noise_sigma_f": sigma,
                "mae_mw": round(mae(y, preds[0.50]), 1),
                "wape_pct": round(wape(y, preds[0.50]) * 100.0, 2),
                "coverage_90_pct": round(interval_coverage(y, preds[0.05], preds[0.95]) * 100.0, 1),
            }
        )
    return results


def _extract_holdout_preview_series(
    eval_df: pd.DataFrame,
    preds_by_q: dict[float, np.ndarray],
    region: RegionConfig,
    n_days: int = 4,
) -> list[dict[str, Any]]:
    """Extract consecutive 24h day-ahead holdout forecast series for hero figures."""
    work = eval_df.copy()
    work["p05"] = preds_by_q[0.05]
    work["p10"] = preds_by_q[0.10]
    work["p50"] = preds_by_q[0.50]
    work["p90"] = preds_by_q[0.90]
    work["p95"] = preds_by_q[0.95]

    # Pick last `n_days` non-overlapping daily origins
    origins = sorted(work["origin_time_utc"].unique())[-n_days:]
    preview = work[work["origin_time_utc"].isin(origins)].sort_values("target_time_utc")
    ts_local = pd.to_datetime(preview["target_time_utc"], utc=True).dt.tz_convert(region.timezone)

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(preview.itertuples(index=False)):
        eia_val = None if pd.isna(row.eia_forecast_mw) else round(float(row.eia_forecast_mw), 1)
        rows.append(
            {
                "timestamp_utc": pd.Timestamp(row.target_time_utc).isoformat(),
                "timestamp_local": ts_local.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                "horizon": int(round(float(row.horizon))),
                "actual_mw": round(float(row.target_demand_mw), 1),
                "eia_forecast_mw": eia_val,
                "p05_mw": round(float(row.p05), 1),
                "p10_mw": round(float(row.p10), 1),
                "p50_mw": round(float(row.p50), 1),
                "p90_mw": round(float(row.p90), 1),
                "p95_mw": round(float(row.p95), 1),
                "temp_f": round(float(row.temp_f), 1),
            }
        )
    return rows


def train_and_evaluate_region(
    region: RegionConfig,
    mode: DataMode = "sample",
    tune: bool = False,
    n_optuna_trials: int = 12,
    settings: Settings | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Run full temporal CV, holdout evaluation, MLflow logging, and production bundle export."""
    cfg_settings = settings or get_settings()
    store = GridPulseStore(cfg_settings)
    panel = store.load_panel(region.region_id, mode=mode)

    logger.info(
        "[%s] Building leak-free multi-horizon feature tables (%d hourly rows)...",
        region.region_id,
        len(panel),
    )
    # Dense stride=6 for training/calibration; clean non-overlapping stride=24 for holdout test evaluation
    sup_dense = build_supervised_dataset(panel, region=region, origin_stride_hours=6)
    sup_daily = build_supervised_dataset(panel, region=region, origin_stride_hours=24)

    cv_splits, holdout_split = make_rolling_origin_splits(sup_dense)

    # Optional Optuna tuning strictly inside the last CV fold (never touches holdout!)
    lgbm_params = dict(DEFAULT_LGBM_PARAMS)
    if tune:
        tune_tr, _, tune_val = cv_splits[-1].slice_frame(sup_dense)
        logger.info(
            "[%s] Tuning LightGBM hyperparameters via Optuna (%d trials)...",
            region.region_id,
            n_optuna_trials,
        )
        lgbm_params = tune_lgbm_hyperparameters(tune_tr, tune_val, n_trials=n_optuna_trials)

    # --- 1. Rolling-Origin Temporal Cross-Validation ---
    cv_summary_by_model: dict[str, list[dict[str, float]]] = {
        "Seasonal Naive (Lag 168h)": [],
        "Ridge + Weather Splines": [],
        "LightGBM Quantile (Raw)": [],
        "LightGBM Quantile + CQR": [],
    }
    cv_fold_details: list[dict[str, Any]] = []

    for split in cv_splits:
        tr_df, cal_df, _ = split.slice_frame(sup_dense)
        _, _, ev_df = split.slice_frame(sup_daily)
        if len(tr_df) < 500 or len(cal_df) < 100 or len(ev_df) < 48:
            continue
        y_ev = ev_df["target_demand_mw"].to_numpy(dtype=float)

        naive = SeasonalNaiveModel().fit(tr_df, cal_df)
        naive_preds = naive.predict_quantiles(ev_df)
        naive_metrics = evaluate_probabilistic_forecast(y_ev, naive_preds)
        base_mae = naive_metrics["mae_mw"]
        cv_summary_by_model[naive.name].append(naive_metrics)

        ridge = RidgeSplineModel().fit(tr_df, cal_df)
        ridge_preds = ridge.predict_quantiles(ev_df)
        ridge_metrics = evaluate_probabilistic_forecast(y_ev, ridge_preds, baseline_mae=base_mae)
        cv_summary_by_model[ridge.name].append(ridge_metrics)

        lgbm = LightGBMCQRModel(params=lgbm_params).fit(tr_df, cal_df)
        raw_preds = lgbm.predict_quantiles(ev_df, apply_cqr=False)
        cqr_preds = lgbm.predict_quantiles(ev_df, apply_cqr=True)
        raw_metrics = evaluate_probabilistic_forecast(y_ev, raw_preds, baseline_mae=base_mae)
        cqr_metrics = evaluate_probabilistic_forecast(y_ev, cqr_preds, baseline_mae=base_mae)
        cv_summary_by_model["LightGBM Quantile (Raw)"].append(raw_metrics)
        cv_summary_by_model["LightGBM Quantile + CQR"].append(cqr_metrics)

        cv_fold_details.append(
            {
                "fold_id": split.fold_id,
                "eval_start_utc": split.eval_start_utc.strftime("%Y-%m-%d"),
                "eval_end_utc": split.eval_end_utc.strftime("%Y-%m-%d"),
                "naive_wape_pct": naive_metrics["wape_pct"],
                "ridge_wape_pct": ridge_metrics["wape_pct"],
                "lgbm_cqr_wape_pct": cqr_metrics["wape_pct"],
                "lgbm_raw_cov90_pct": raw_metrics["coverage_90_pct"],
                "lgbm_cqr_cov90_pct": cqr_metrics["coverage_90_pct"],
            }
        )

    cv_means: dict[str, dict[str, float]] = {}
    for model_name, fold_list in cv_summary_by_model.items():
        if not fold_list:
            continue
        keys = fold_list[0].keys()
        cv_means[model_name] = {
            k: round(float(np.mean([f[k] for f in fold_list])), 2) for k in keys
        }

    # --- 2. Untouched Holdout Test Evaluation (All 4 Model Classes + EIA Benchmark) ---
    ho_tr, ho_cal, _ = holdout_split.slice_frame(sup_dense)
    _, _, ho_ev = holdout_split.slice_frame(sup_daily)
    y_test = ho_ev["target_demand_mw"].to_numpy(dtype=float)

    logger.info(
        "[%s] Evaluating all models on untouched 45-day holdout (%s to %s, %d rows)...",
        region.region_id,
        holdout_split.eval_start_utc.strftime("%Y-%m-%d"),
        holdout_split.eval_end_utc.strftime("%Y-%m-%d"),
        len(ho_ev),
    )

    naive_ho = SeasonalNaiveModel().fit(ho_tr, ho_cal)
    naive_ho_preds = naive_ho.predict_quantiles(ho_ev)
    naive_ho_metrics = evaluate_probabilistic_forecast(y_test, naive_ho_preds)
    test_base_mae = naive_ho_metrics["mae_mw"]

    ridge_ho = RidgeSplineModel().fit(ho_tr, ho_cal)
    ridge_ho_preds = ridge_ho.predict_quantiles(ho_ev)
    ridge_ho_metrics = evaluate_probabilistic_forecast(
        y_test, ridge_ho_preds, baseline_mae=test_base_mae
    )

    sarimax_ho = SarimaxBenchmarkModel(train_window_days=60)
    sarimax_ho_preds = sarimax_ho.forecast_over_eval_origins(
        panel=panel,
        eval_df=ho_ev,
        region=region,
        train_end_utc=holdout_split.cal_end_utc,
    )
    sarimax_ho_metrics = evaluate_probabilistic_forecast(
        y_test, sarimax_ho_preds, baseline_mae=test_base_mae
    )

    lgbm_ho = LightGBMCQRModel(params=lgbm_params).fit(ho_tr, ho_cal)
    lgbm_raw_preds = lgbm_ho.predict_quantiles(ho_ev, apply_cqr=False)
    lgbm_cqr_preds = lgbm_ho.predict_quantiles(ho_ev, apply_cqr=True)
    lgbm_raw_metrics = evaluate_probabilistic_forecast(
        y_test, lgbm_raw_preds, baseline_mae=test_base_mae
    )
    lgbm_cqr_metrics = evaluate_probabilistic_forecast(
        y_test, lgbm_cqr_preds, baseline_mae=test_base_mae
    )

    holdout_benchmarks: list[dict[str, Any]] = [
        {"model": naive_ho.name, "family": "Baseline", **naive_ho_metrics},
        {"model": ridge_ho.name, "family": "Linear / Spline", **ridge_ho_metrics},
        {"model": sarimax_ho.name, "family": "Classical State-Space", **sarimax_ho_metrics},
        {"model": "LightGBM Quantile (Raw)", "family": "GBDT Quantile", **lgbm_raw_metrics},
        {"model": "LightGBM Quantile + CQR", "family": "GBDT + Conformal", **lgbm_cqr_metrics},
    ]

    # Include EIA Day-Ahead Utility Forecast benchmark if present
    eia_valid = ho_ev["eia_forecast_mw"].notna().to_numpy()
    if int(np.sum(eia_valid)) >= 48:
        eia_metrics = evaluate_probabilistic_forecast(
            y_test[eia_valid],
            {0.50: ho_ev.loc[eia_valid, "eia_forecast_mw"].to_numpy(dtype=float)},
            baseline_mae=test_base_mae,
        )
        holdout_benchmarks.append(
            {
                "model": "EIA Day-Ahead Forecast (DF)",
                "family": "External Utility Benchmark",
                **eia_metrics,
            }
        )

    # Detailed error slices, calibration curves, SHAP, and weather-noise sensitivity
    horizon_profile = _compute_horizon_slices(ho_ev, lgbm_cqr_preds)
    temp_regimes = _compute_temperature_regime_slices(ho_ev, lgbm_cqr_preds)
    reliability_raw = calibration_reliability_curve(y_test, lgbm_raw_preds)
    reliability_cqr = calibration_reliability_curve(y_test, lgbm_cqr_preds)
    shap_importance = compute_global_shap_importance(lgbm_ho, ho_ev)
    weather_sensitivity = _compute_weather_noise_sensitivity(lgbm_ho, ho_ev)
    holdout_preview = _extract_holdout_preview_series(
        ho_ev, lgbm_cqr_preds, region=region, n_days=4
    )

    # --- 3. Fit Production Model on Freshest Available History (Train + 21d CQR Calibration) ---
    max_ts = sup_dense["origin_time_utc"].max()
    prod_cal_start = max_ts - pd.Timedelta(days=21)
    prod_train_end = prod_cal_start - pd.Timedelta(hours=24)
    prod_tr = sup_dense[sup_dense["target_time_utc"] <= prod_train_end].copy()
    prod_cal = sup_dense[sup_dense["origin_time_utc"] >= prod_cal_start].copy()

    prod_model = LightGBMCQRModel(params=lgbm_params).fit(prod_tr, prod_cal)
    reference_stats = _extract_reference_stats(prod_tr)

    trained_at_utc = datetime.now(UTC).isoformat()
    model_version = f"v1-{region.region_id.lower()}-{datetime.now(UTC).strftime('%Y%m%d')}"

    # --- 4. Log Experiment to MLflow ---
    mlflow_run_id: str | None = None
    if log_mlflow:
        try:
            tracking_uri = cfg_settings.mlflow_tracking_uri
            if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
                db_rel = tracking_uri.replace("sqlite:///", "", 1)
                db_abs = cfg_settings.resolve_path(Path(db_rel))
                tracking_uri = f"sqlite:///{db_abs}"
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(f"gridpulse-{region.region_id.lower()}")
            with mlflow.start_run(run_name=f"{region.region_id}_{mode}_lgbm_cqr") as run:
                mlflow_run_id = run.info.run_id
                mlflow.log_params(
                    {
                        "region_id": region.region_id,
                        "data_mode": mode,
                        "n_features": len(FEATURE_COLUMNS),
                        "tuned_with_optuna": tune,
                        **{f"lgbm_{k}": v for k, v in lgbm_params.items() if k != "verbose"},
                    }
                )
                for k, v in lgbm_cqr_metrics.items():
                    mlflow.log_metric(f"holdout_cqr_{k}", float(v))
                for k, v in lgbm_raw_metrics.items():
                    mlflow.log_metric(f"holdout_raw_{k}", float(v))
                mlflow.log_metric("holdout_naive_wape_pct", float(naive_ho_metrics["wape_pct"]))
                mlflow.log_metric("holdout_ridge_wape_pct", float(ridge_ho_metrics["wape_pct"]))
                mlflow.log_metric("holdout_sarimax_wape_pct", float(sarimax_ho_metrics["wape_pct"]))
        except Exception as exc:
            logger.warning("[%s] MLflow logging skipped due to: %s", region.region_id, exc)

    # --- 5. Persist Production Bundle & Structured Evaluation JSON ---
    artifacts_dir = cfg_settings.resolved_artifacts_dir
    models_dir = artifacts_dir / "models"
    evals_dir = artifacts_dir / "evaluations"
    models_dir.mkdir(parents=True, exist_ok=True)
    evals_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "region_id": region.region_id,
        "model_version": model_version,
        "trained_at_utc": trained_at_utc,
        "data_mode": mode,
        "mlflow_run_id": mlflow_run_id,
        "feature_columns": list(FEATURE_COLUMNS),
        "model": prod_model,
        "cqr_offsets": prod_model.cqr_offsets_,
        "reference_stats": reference_stats,
        "holdout_wape_pct": lgbm_cqr_metrics["wape_pct"],
        "holdout_coverage_90_pct": lgbm_cqr_metrics["coverage_90_pct"],
    }
    bundle_path = models_dir / f"{region.region_id.lower()}_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)

    evaluation_payload: dict[str, Any] = {
        "region_id": region.region_id,
        "region_name": region.name,
        "short_name": region.short_name,
        "data_mode": mode,
        "model_version": model_version,
        "trained_at_utc": trained_at_utc,
        "mlflow_run_id": mlflow_run_id,
        "holdout_window": {
            "start_utc": holdout_split.eval_start_utc.strftime("%Y-%m-%d"),
            "end_utc": holdout_split.eval_end_utc.strftime("%Y-%m-%d"),
            "n_observations": int(len(ho_ev)),
        },
        "cv_means": cv_means,
        "cv_folds": cv_fold_details,
        "holdout_benchmarks": holdout_benchmarks,
        "cqr_offsets_holdout": lgbm_ho.cqr_offsets_,
        "cqr_offsets_production": prod_model.cqr_offsets_,
        "horizon_profile": horizon_profile,
        "temperature_regimes": temp_regimes,
        "reliability_raw": reliability_raw,
        "reliability_cqr": reliability_cqr,
        "shap_importance": shap_importance,
        "weather_noise_sensitivity": weather_sensitivity,
        "holdout_preview": holdout_preview,
    }
    eval_path = evals_dir / f"{region.region_id.lower()}_evaluation.json"
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    logger.info(
        "[%s] Complete — LightGBM+CQR Holdout WAPE: %.2f%% | Skill vs Naive: %.1f%% | 90%% Cov: %.1f%%",
        region.region_id,
        lgbm_cqr_metrics["wape_pct"],
        lgbm_cqr_metrics["skill_vs_naive_pct"],
        lgbm_cqr_metrics["coverage_90_pct"],
    )
    return evaluation_payload
