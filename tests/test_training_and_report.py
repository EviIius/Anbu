"""End-to-end integration tests for training, SARIMAX, Optuna tuning, SHAP, and figure generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridpulse.config import Settings, get_region
from gridpulse.features.pipeline import build_supervised_dataset
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.modeling import train as train_mod
from gridpulse.modeling.explain import compute_global_shap_importance
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel, tune_lgbm_hyperparameters
from gridpulse.modeling.report import generate_all_figures
from gridpulse.storage import GridPulseStore


def test_optuna_tuner_and_global_shap_importance() -> None:
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=65, seed=51)
    sup = build_supervised_dataset(panel, region=region, origin_stride_hours=24)

    n = len(sup)
    tr = sup.iloc[: int(n * 0.65)].copy()
    cal = sup.iloc[int(n * 0.65) : int(n * 0.85)].copy()
    va = sup.iloc[int(n * 0.85) :].copy()

    tuned = tune_lgbm_hyperparameters(tr, va, n_trials=2, seed=42)
    assert "num_leaves" in tuned and "learning_rate" in tuned

    model = LightGBMCQRModel(
        params={"n_estimators": 30, "num_leaves": 15, "learning_rate": 0.1}
    ).fit(tr, cal)
    shap_items = compute_global_shap_importance(model, va, max_samples=50, top_k=6)
    assert len(shap_items) == 6
    assert shap_items[0]["mean_abs_shap_mw"] >= shap_items[-1]["mean_abs_shap_mw"] > 0.0


def test_full_train_evaluate_and_figure_generation_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise train_and_evaluate_region (including SARIMAX & CQR) and generate_all_figures fast."""
    settings = Settings(
        GRIDPULSE_DATA_MODE="sample",
        GRIDPULSE_DATA_DIR=tmp_path / "data",
        GRIDPULSE_ARTIFACTS_DIR=tmp_path / "artifacts",
        GRIDPULSE_DOCS_FIGURES_DIR=tmp_path / "figures",
        MLFLOW_TRACKING_URI=f"sqlite:///{tmp_path / 'mlflow.db'}",
    )
    store = GridPulseStore(settings)
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=220, seed=77)
    store.save_panel(panel, "DUK", mode="sample")

    # Speed up LightGBM & SARIMAX inside unit test while exercising full code paths
    fast_lgbm = {
        **train_mod.DEFAULT_LGBM_PARAMS,
        "n_estimators": 20,
        "num_leaves": 15,
        "learning_rate": 0.1,
        "n_jobs": 2,
    }
    monkeypatch.setattr(train_mod, "DEFAULT_LGBM_PARAMS", fast_lgbm)

    eval_payload = train_mod.train_and_evaluate_region(
        region=region,
        mode="sample",
        tune=False,
        settings=settings,
        log_mlflow=False,
    )

    assert eval_payload["region_id"] == "DUK"
    models_evaluated = {b["model"] for b in eval_payload["holdout_benchmarks"]}
    assert {
        "Seasonal Naive (Lag 168h)",
        "Ridge + Weather Splines",
        "SARIMAX + Weather Exog",
        "LightGBM Quantile (Raw)",
        "LightGBM Quantile + CQR",
        "EIA Day-Ahead Forecast (DF)",
    }.issubset(models_evaluated)
    assert len(eval_payload["horizon_profile"]) == 24
    assert len(eval_payload["weather_noise_sensitivity"]) == 3
    assert (tmp_path / "artifacts" / "models" / "duk_bundle.joblib").exists()
    assert (tmp_path / "artifacts" / "evaluations" / "duk_evaluation.json").exists()

    # Exercise all 5 Matplotlib figure generators on the isolated artifact
    created_figs = generate_all_figures(regions=["DUK"], settings=settings)
    assert len(created_figs) == 5
    for fig_path in created_figs:
        assert fig_path.exists() and fig_path.stat().st_size > 10_000
