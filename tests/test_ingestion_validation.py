"""Unit tests for EIA normalization, multi-station weather aggregation, and data validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridpulse.config import get_region, load_regions
from gridpulse.ingestion.eia import EIAClient
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.ingestion.validation import validate_and_clean_panel
from gridpulse.ingestion.weather import OpenMeteoClient


def test_region_registry_contains_duk_and_erco() -> None:
    regions = load_regions()
    assert "DUK" in regions
    assert "ERCO" in regions
    assert abs(sum(s.weight for s in regions["DUK"].stations) - 1.0) < 1e-6
    assert abs(sum(s.weight for s in regions["ERCO"].stations) - 1.0) < 1e-6
    with pytest.raises(KeyError):
        get_region("UNKNOWN_BA")


def test_eia_normalize_records_pivots_wide_utc() -> None:
    raw_rows = [
        {"period": "2026-06-01T00", "type": "D", "value": "14200"},
        {"period": "2026-06-01T00", "type": "DF", "value": "14100"},
        {"period": "2026-06-01T00", "type": "NG", "value": "14500"},
        {"period": "2026-06-01T01", "type": "D", "value": "13850"},
    ]
    df = EIAClient.normalize_records(raw_rows, "DUK")
    assert len(df) == 2
    assert str(df["timestamp_utc"].dt.tz) == "UTC"
    assert df.loc[0, "demand_mw"] == pytest.approx(14200.0)
    assert df.loc[0, "eia_forecast_mw"] == pytest.approx(14100.0)
    assert np.isnan(df.loc[1, "eia_forecast_mw"])


def test_open_meteo_weighted_station_aggregation() -> None:
    ts = pd.date_range("2026-07-01", periods=3, freq="1h", tz="UTC")
    s1 = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "temp_f": [80.0, 82.0, 84.0],
            "humidity_pct": [60.0, 60.0, 60.0],
            "wind_speed_mph": [5.0, 5.0, 5.0],
            "solar_radiation_wm2": [400.0, 500.0, 600.0],
            "apparent_temp_f": [82.0, 84.0, 86.0],
        }
    )
    s2 = pd.DataFrame(
        {
            "timestamp_utc": ts,
            "temp_f": [90.0, 92.0, 94.0],
            "humidity_pct": [40.0, 40.0, 40.0],
            "wind_speed_mph": [15.0, 15.0, 15.0],
            "solar_radiation_wm2": [600.0, 700.0, 800.0],
            "apparent_temp_f": [92.0, 94.0, 96.0],
        }
    )
    agg = OpenMeteoClient.aggregate_stations([(0.75, s1), (0.25, s2)])
    assert agg.loc[0, "temp_f"] == pytest.approx(82.5)
    assert agg.loc[0, "humidity_pct"] == pytest.approx(55.0)
    assert agg.loc[2, "wind_speed_mph"] == pytest.approx(7.5)


def test_validation_removes_duplicates_flags_oob_and_uses_causal_fill() -> None:
    region = get_region("DUK")
    df = generate_sample_panel(region, n_days=10, seed=7)

    # Inject duplicate row, impossible negative demand, and 1-hour missing gap
    dup = df.iloc[[5]].copy()
    corrupted = pd.concat([df, dup], ignore_index=True)
    corrupted.loc[20, "demand_mw"] = -500.0  # Out of bounds
    prev_val = float(corrupted.loc[19, "demand_mw"])
    corrupted = corrupted.drop(index=40).reset_index(drop=True)  # Missing 1 hour

    clean, report = validate_and_clean_panel(corrupted, region)
    assert report.passed is True
    assert report.duplicate_timestamps_removed == 1
    assert report.out_of_bounds_demand_flagged == 1
    assert clean["timestamp_utc"].is_monotonic_increasing
    # Row 20 must be causally forward-filled from row 19, never peeking at row 21
    assert float(clean.loc[20, "demand_mw"]) == pytest.approx(prev_val)
