"""Tests for rolling-origin CV ordering, non-crossing CQR quantiles, and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from gridpulse.config import get_region
from gridpulse.features.pipeline import build_supervised_dataset
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.modeling.baselines import RidgeSplineModel, SeasonalNaiveModel
from gridpulse.modeling.cv import make_rolling_origin_splits
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel
from gridpulse.modeling.metrics import (
    evaluate_probabilistic_forecast,
    interval_coverage,
    pinball_loss,
    winkler_score,
)


def test_rolling_origin_cv_enforces_chronology_and_embargo() -> None:
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=260, seed=19)
    sup = build_supervised_dataset(panel, region=region, origin_stride_hours=24)

    cv_splits, holdout = make_rolling_origin_splits(
        sup, n_cv_folds=3, cal_days=14, val_days=14, test_days=21, embargo_hours=24
    )
    assert len(cv_splits) >= 2
    for split in [*cv_splits, holdout]:
        tr, cal, ev = split.slice_frame(sup)
        assert len(tr) > 0 and len(cal) > 0 and len(ev) > 0
        assert tr["target_time_utc"].max() < cal["origin_time_utc"].min()
        assert cal["target_time_utc"].max() < ev["origin_time_utc"].min()

    # CV folds must strictly precede holdout evaluation
    assert cv_splits[-1].eval_end_utc < holdout.eval_start_utc


def test_lgbm_cqr_non_crossing_and_beats_seasonal_naive() -> None:
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=160, seed=23)
    sup = build_supervised_dataset(panel, region=region, origin_stride_hours=12)
    _, split = make_rolling_origin_splits(
        sup, n_cv_folds=2, cal_days=14, val_days=14, test_days=14, embargo_hours=24
    )
    tr, cal, ev = split.slice_frame(sup)
    y_ev = ev["target_demand_mw"].to_numpy(dtype=float)

    naive = SeasonalNaiveModel().fit(tr, cal)
    naive_m = evaluate_probabilistic_forecast(y_ev, naive.predict_quantiles(ev))

    ridge = RidgeSplineModel().fit(tr, cal)
    ridge_m = evaluate_probabilistic_forecast(
        y_ev, ridge.predict_quantiles(ev), baseline_mae=naive_m["mae_mw"]
    )

    fast_params = {"n_estimators": 80, "num_leaves": 31, "learning_rate": 0.08}
    lgbm = LightGBMCQRModel(params=fast_params).fit(tr, cal)
    preds = lgbm.predict_quantiles(ev, apply_cqr=True)

    # Strictly non-crossing quantiles across every single row
    assert np.all(preds[0.05] <= preds[0.10] + 1e-9)
    assert np.all(preds[0.10] <= preds[0.50] + 1e-9)
    assert np.all(preds[0.50] <= preds[0.90] + 1e-9)
    assert np.all(preds[0.90] <= preds[0.95] + 1e-9)

    lgbm_m = evaluate_probabilistic_forecast(y_ev, preds, baseline_mae=naive_m["mae_mw"])
    assert lgbm_m["mae_mw"] < naive_m["mae_mw"]
    assert ridge_m["mae_mw"] < naive_m["mae_mw"]
    assert lgbm_m["skill_vs_naive_pct"] > 10.0
    assert 70.0 <= lgbm_m["coverage_90_pct"] <= 100.0


def test_probabilistic_metric_sanity() -> None:
    y = np.array([100.0, 200.0, 300.0])
    lo = np.array([90.0, 190.0, 290.0])
    hi = np.array([110.0, 210.0, 310.0])
    assert interval_coverage(y, lo, hi) == pytest.approx(1.0)
    assert winkler_score(y, lo, hi, alpha=0.10) == pytest.approx(20.0)
    # Perfect median prediction has zero pinball loss
    assert pinball_loss(y, y, 0.50) == pytest.approx(0.0)
