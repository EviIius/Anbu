"""Unit tests for PSI/KS drift detection and automated retraining policy triggers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridpulse.config import MonitoringThresholds
from gridpulse.monitoring.drift import (
    compute_feature_drift,
    compute_psi,
    evaluate_health_policy,
)


def test_psi_detects_distribution_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(65.0, 10.0, size=2000)
    same = rng.normal(65.0, 10.0, size=1000)
    shifted = rng.normal(85.0, 10.0, size=1000)

    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25


def test_health_policy_escalates_on_drift_and_coverage_drop() -> None:
    thresholds = MonitoringThresholds()
    rng = np.random.default_rng(7)
    ref_stats = {
        "temp_f": rng.normal(65.0, 8.0, size=1000).tolist(),
        "cdd": np.maximum(rng.normal(65.0, 8.0, size=1000) - 65.0, 0.0).tolist(),
    }

    # Healthy scenario
    ok_df = pd.DataFrame(
        {
            "temp_f": rng.normal(65.5, 8.0, size=400),
            "cdd": np.maximum(rng.normal(65.5, 8.0, size=400) - 65.0, 0.0),
        }
    )
    drift_ok = compute_feature_drift(ref_stats, ok_df, thresholds)
    status_ok, _ = evaluate_health_policy(drift_ok, 1.9, 1.8, 90.0, 81.0, thresholds)
    assert status_ok == "HEALTHY"

    # Severe heatwave shift -> RETRAIN_RECOMMENDED
    hot_df = pd.DataFrame(
        {
            "temp_f": rng.normal(92.0, 5.0, size=400),
            "cdd": np.maximum(rng.normal(92.0, 5.0, size=400) - 65.0, 0.0),
        }
    )
    drift_hot = compute_feature_drift(ref_stats, hot_df, thresholds)
    status_hot, reasons_hot = evaluate_health_policy(drift_hot, 2.9, 1.8, 76.0, 68.0, thresholds)
    assert status_hot == "RETRAIN_RECOMMENDED"
    assert len(reasons_hot) >= 2
