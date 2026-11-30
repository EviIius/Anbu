"""TreeSHAP global and per-forecast demand driver attribution."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap

from gridpulse.features.pipeline import FEATURE_COLUMNS
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel

FEATURE_LABELS: dict[str, str] = {
    "demand_lag_24h": "Demand 24h Ago",
    "demand_lag_48h": "Demand 48h Ago",
    "demand_lag_168h": "Demand 1 Week Ago",
    "demand_lag_336h": "Demand 2 Weeks Ago",
    "demand_same_hour_2wk_mean": "2-Week Same-Hour Mean",
    "origin_demand_mw": "Forecast-Origin Demand",
    "origin_roll_24h_mean": "Origin 24h Mean Demand",
    "origin_roll_168h_mean": "Origin 7d Mean Demand",
    "origin_roll_168h_max": "Origin 7d Peak Demand",
    "origin_ramp_3h": "3h Pre-Origin Load Ramp",
    "temp_f": "Temperature (°F)",
    "apparent_temp_f": "Apparent Temp / Heat Index (°F)",
    "cdd": "Cooling Degree Days (CDD)",
    "cdd_sq": "Cooling Degree Days²",
    "hdd": "Heating Degree Days (HDD)",
    "hdd_sq": "Heating Degree Days²",
    "temp_roll_24h": "24h Thermal Inertia (°F)",
    "temp_ramp_3h": "3h Temperature Ramp",
    "temp_delta_vs_origin": "Temp Change vs Origin",
    "heat_stress_index": "Humidity Heat Stress",
    "cdd_x_hour_peak": "Afternoon Peak × CDD",
    "hdd_x_hour_morning": "Morning Ramp × HDD",
    "humidity_pct": "Relative Humidity (%)",
    "wind_speed_mph": "Wind Speed (mph)",
    "solar_radiation_wm2": "Solar Radiation (W/m²)",
    "hour_local": "Local Hour of Day",
    "hour_sin": "Hour Cycle (sin)",
    "hour_cos": "Hour Cycle (cos)",
    "dow_local": "Day of Week",
    "is_weekend": "Weekend Flag",
    "is_holiday": "U.S. Holiday Flag",
    "is_business_hour": "Commercial Business Hour",
    "horizon": "Forecast Horizon (h)",
}


def compute_global_shap_importance(
    model: LightGBMCQRModel,
    df: pd.DataFrame,
    max_samples: int = 400,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Compute mean |SHAP| feature importance in MW on the median quantile model."""
    sample = df[FEATURE_COLUMNS]
    if len(sample) > max_samples:
        sample = sample.sample(n=max_samples, random_state=42)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(model.median_model)
        shap_vals = np.asarray(explainer.shap_values(sample), dtype=float)

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    return [
        {
            "feature": FEATURE_COLUMNS[idx],
            "label": FEATURE_LABELS.get(FEATURE_COLUMNS[idx], FEATURE_COLUMNS[idx]),
            "mean_abs_shap_mw": round(float(mean_abs[idx]), 2),
        }
        for idx in order
    ]


def explain_forecast_row(
    model: LightGBMCQRModel,
    row_df: pd.DataFrame,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Return top positive/negative MW SHAP drivers for a specific forecast hour."""
    x = row_df[FEATURE_COLUMNS].iloc[[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(model.median_model)
        shap_vals = np.asarray(explainer.shap_values(x), dtype=float).ravel()

    order = np.argsort(np.abs(shap_vals))[::-1][:top_k]
    return [
        {
            "feature": FEATURE_COLUMNS[idx],
            "label": FEATURE_LABELS.get(FEATURE_COLUMNS[idx], FEATURE_COLUMNS[idx]),
            "feature_value": round(float(x.iloc[0, idx]), 2),
            "shap_mw": round(float(shap_vals[idx]), 1),
        }
        for idx in order
    ]
