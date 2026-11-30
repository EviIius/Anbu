"""Automated anti-leakage tests verifying strict forecast-origin causal invariance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridpulse.config import get_region
from gridpulse.features.pipeline import (
    FEATURE_COLUMNS,
    build_inference_features,
    build_supervised_dataset,
)
from gridpulse.ingestion.sample_data import generate_sample_panel


def test_future_demand_perturbation_has_zero_effect_on_origin_features() -> None:
    """Mutating every demand value strictly after t_0 must leave all 1-24h features bitwise identical."""
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=25, seed=11)

    sup_clean = build_supervised_dataset(panel, region=region, origin_stride_hours=12)
    # Choose an origin in the middle of the series
    chosen_origin = sup_clean["origin_time_utc"].unique()[5]

    # Aggressively corrupt ALL demand values strictly after `chosen_origin`
    corrupted = panel.copy()
    future_mask = corrupted["timestamp_utc"] > chosen_origin
    assert int(future_mask.sum()) >= 48
    corrupted.loc[future_mask, "demand_mw"] = 999_999.0

    sup_corrupted = build_supervised_dataset(corrupted, region=region, origin_stride_hours=12)

    orig_clean = sup_clean[sup_clean["origin_time_utc"] == chosen_origin][
        FEATURE_COLUMNS
    ].reset_index(drop=True)
    orig_corrupted = sup_corrupted[sup_corrupted["origin_time_utc"] == chosen_origin][
        FEATURE_COLUMNS
    ].reset_index(drop=True)

    assert len(orig_clean) == 24
    pd.testing.assert_frame_equal(orig_clean, orig_corrupted, check_exact=True)


def test_inference_features_match_supervised_pipeline_and_temperature_shock() -> None:
    """Single-origin inference builder must match training features and respond to temp_delta_f."""
    region = get_region("ERCO")
    panel = generate_sample_panel(region, n_days=22, seed=21)

    sup = build_supervised_dataset(panel, region=region, origin_stride_hours=24)
    last_origin = sup["origin_time_utc"].max()
    sup_slice = sup[sup["origin_time_utc"] == last_origin].sort_values("horizon")

    hist = panel[panel["timestamp_utc"] <= last_origin].reset_index(drop=True)
    fut = panel[panel["timestamp_utc"] > last_origin].iloc[:24].reset_index(drop=True)

    inf_base = build_inference_features(hist, fut, region=region, temp_delta_f=0.0)
    np.testing.assert_allclose(
        inf_base[FEATURE_COLUMNS].to_numpy(dtype=float),
        sup_slice[FEATURE_COLUMNS].to_numpy(dtype=float),
        rtol=1e-6,
        atol=1e-5,
    )

    inf_hot = build_inference_features(hist, fut, region=region, temp_delta_f=8.0)
    assert float(inf_hot["temp_f"].mean()) == pytest.approx(float(inf_base["temp_f"].mean()) + 8.0)
    assert float(inf_hot["cdd"].sum()) >= float(inf_base["cdd"].sum())
