"""Forecast-origin-aligned multi-horizon (1-24h) feature engineering pipeline.

Guarantees zero target leakage: for any forecast origin t_0 and horizon h in [1, 24],
every demand-derived feature strictly references timestamps <= t_0.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from gridpulse.config import RegionConfig

HORIZONS: tuple[int, ...] = tuple(range(1, 25))
MIN_HISTORY_HOURS: int = 336  # 14 days required for lag_336h

FEATURE_COLUMNS: list[str] = [
    # Horizon & origin demand state (strictly <= t_0)
    "horizon",
    "origin_demand_mw",
    "origin_demand_lag_24h",
    "origin_demand_lag_168h",
    "origin_ramp_3h",
    "origin_roll_24h_mean",
    "origin_roll_24h_std",
    "origin_roll_168h_mean",
    "origin_roll_168h_max",
    "demand_recent_ratio",
    # Target-aligned demand lags (strictly <= t_0 since h <= 24)
    "demand_lag_24h",
    "demand_lag_48h",
    "demand_lag_168h",
    "demand_lag_336h",
    "demand_same_hour_2wk_mean",
    # Target-time weather & thermal physics
    "temp_f",
    "apparent_temp_f",
    "humidity_pct",
    "wind_speed_mph",
    "solar_radiation_wm2",
    "cdd",
    "hdd",
    "cdd_sq",
    "hdd_sq",
    "temp_roll_24h",
    "temp_ramp_3h",
    "temp_delta_vs_origin",
    "heat_stress_index",
    # Target-time calendar & diurnal interactions
    "hour_local",
    "hour_sin",
    "hour_cos",
    "dow_local",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "is_business_hour",
    "cdd_x_hour_peak",
    "hdd_x_hour_morning",
]

DRIFT_MONITOR_FEATURES: list[str] = [
    "temp_f",
    "cdd",
    "hdd",
    "humidity_pct",
    "origin_demand_mw",
]


def _calendar_features(ts_utc: pd.Series, timezone: str) -> pd.DataFrame:
    """Compute deterministic local calendar, cyclical, and U.S. holiday indicators."""
    ts_local = pd.to_datetime(ts_utc, utc=True).dt.tz_convert(timezone)
    hour = ts_local.dt.hour.to_numpy(dtype=float)
    dow = ts_local.dt.dayofweek.to_numpy(dtype=float)
    doy = ts_local.dt.dayofyear.to_numpy(dtype=float)
    is_weekend = (dow >= 5).astype(float)

    years = sorted(set(ts_local.dt.year.tolist()))
    us_hols = holidays.US(years=years)
    is_holiday = np.array([d.date() in us_hols for d in ts_local], dtype=float)
    is_business = ((is_weekend == 0) & (is_holiday == 0) & (hour >= 8) & (hour <= 18)).astype(float)

    return pd.DataFrame(
        {
            "hour_local": hour,
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "dow_local": dow,
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25),
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "is_business_hour": is_business,
        }
    )


def build_supervised_dataset(
    panel: pd.DataFrame,
    region: RegionConfig,
    horizons: tuple[int, ...] = HORIZONS,
    origin_stride_hours: int = 6,
    max_horizon: int = 24,
) -> pd.DataFrame:
    """Build leak-free multi-horizon supervised training/evaluation table.

    Each row represents a single `(origin_time_utc, horizon)` forecast pair targeting
    `target_time_utc = origin_time_utc + horizon hours`.
    """
    if max(horizons) > 24 or min(horizons) < 1:
        raise ValueError("Horizons must lie within [1, 24] to guarantee lag-24h anti-leakage.")

    df = panel.sort_values("timestamp_utc").reset_index(drop=True).copy()
    n = len(df)
    if n <= MIN_HISTORY_HOURS + max_horizon:
        raise ValueError(
            f"Panel requires at least {MIN_HISTORY_HOURS + max_horizon + 1} hourly rows, got {n}."
        )

    demand = df["demand_mw"].to_numpy(dtype=float)
    temp = df["temp_f"].to_numpy(dtype=float)
    app_temp = df["apparent_temp_f"].to_numpy(dtype=float)
    humidity = df["humidity_pct"].to_numpy(dtype=float)
    wind = df["wind_speed_mph"].to_numpy(dtype=float)
    solar = df["solar_radiation_wm2"].to_numpy(dtype=float)
    ts_utc = pd.to_datetime(df["timestamp_utc"], utc=True)
    eia_fc = (
        df["eia_forecast_mw"].to_numpy(dtype=float)
        if "eia_forecast_mw" in df.columns
        else np.full(n, np.nan)
    )

    # Precompute strictly causal rolling demand & weather series
    demand_s = pd.Series(demand)
    roll_24_mean = demand_s.rolling(24, min_periods=24).mean().to_numpy()
    roll_24_std = demand_s.rolling(24, min_periods=24).std().fillna(0.0).to_numpy()
    roll_168_mean = demand_s.rolling(168, min_periods=168).mean().to_numpy()
    roll_168_max = demand_s.rolling(168, min_periods=168).max().to_numpy()

    temp_s = pd.Series(temp)
    temp_roll_24 = temp_s.rolling(24, min_periods=1).mean().to_numpy()
    temp_ramp_3 = temp_s.diff(3).fillna(0.0).to_numpy()

    cal_all = _calendar_features(ts_utc, region.timezone)

    origin_indices = np.arange(MIN_HISTORY_HOURS, n - max_horizon, origin_stride_hours, dtype=int)
    blocks: list[pd.DataFrame] = []

    for h in horizons:
        t_idx = origin_indices + h
        t_temp = temp[t_idx]
        t_hum = humidity[t_idx]
        cdd = np.maximum(t_temp - 65.0, 0.0)
        hdd = np.maximum(65.0 - t_temp, 0.0)

        cal = cal_all.iloc[t_idx].reset_index(drop=True)
        hour_local = cal["hour_local"].to_numpy(dtype=float)

        lag_24 = demand[t_idx - 24]
        lag_48 = demand[t_idx - 48]
        lag_168 = demand[t_idx - 168]
        lag_336 = demand[t_idx - 336]

        orig_d = demand[origin_indices]
        orig_168_mean = roll_168_mean[origin_indices]

        block = pd.DataFrame(
            {
                "origin_time_utc": ts_utc.iloc[origin_indices].to_numpy(),
                "target_time_utc": ts_utc.iloc[t_idx].to_numpy(),
                "region_id": region.region_id,
                "target_demand_mw": demand[t_idx],
                "eia_forecast_mw": eia_fc[t_idx],
                "horizon": np.full(len(origin_indices), float(h)),
                "origin_demand_mw": orig_d,
                "origin_demand_lag_24h": demand[origin_indices - 24],
                "origin_demand_lag_168h": demand[origin_indices - 168],
                "origin_ramp_3h": orig_d - demand[origin_indices - 3],
                "origin_roll_24h_mean": roll_24_mean[origin_indices],
                "origin_roll_24h_std": roll_24_std[origin_indices],
                "origin_roll_168h_mean": orig_168_mean,
                "origin_roll_168h_max": roll_168_max[origin_indices],
                "demand_recent_ratio": orig_d / np.maximum(orig_168_mean, 1.0),
                "demand_lag_24h": lag_24,
                "demand_lag_48h": lag_48,
                "demand_lag_168h": lag_168,
                "demand_lag_336h": lag_336,
                "demand_same_hour_2wk_mean": 0.5 * (lag_168 + lag_336),
                "temp_f": t_temp,
                "apparent_temp_f": app_temp[t_idx],
                "humidity_pct": t_hum,
                "wind_speed_mph": wind[t_idx],
                "solar_radiation_wm2": solar[t_idx],
                "cdd": cdd,
                "hdd": hdd,
                "cdd_sq": cdd**2,
                "hdd_sq": hdd**2,
                "temp_roll_24h": temp_roll_24[t_idx],
                "temp_ramp_3h": temp_ramp_3[t_idx],
                "temp_delta_vs_origin": t_temp - temp[origin_indices],
                "heat_stress_index": cdd * (t_hum / 100.0),
                "cdd_x_hour_peak": cdd * np.exp(-0.5 * ((hour_local - 16.5) / 4.0) ** 2),
                "hdd_x_hour_morning": hdd * np.exp(-0.5 * ((hour_local - 7.5) / 3.5) ** 2),
            }
        )
        for col in cal.columns:
            block[col] = cal[col].to_numpy()
        blocks.append(block)

    out = pd.concat(blocks, ignore_index=True)
    out["origin_time_utc"] = pd.to_datetime(out["origin_time_utc"], utc=True)
    out["target_time_utc"] = pd.to_datetime(out["target_time_utc"], utc=True)
    out = out.sort_values(["origin_time_utc", "horizon"]).reset_index(drop=True)
    return out


def build_inference_features(
    history_panel: pd.DataFrame,
    future_weather: pd.DataFrame,
    region: RegionConfig,
    temp_delta_f: float = 0.0,
) -> pd.DataFrame:
    """Build 1-24h inference feature rows for a single forecast origin `t_0`.

    Supports interactive What-If temperature shock simulation (`temp_delta_f`) by
    consistently recomputing temperature, apparent temperature, HDD/CDD, thermal
    inertia, ramps, and hour-of-day thermal interactions.
    """
    hist = history_panel.sort_values("timestamp_utc").reset_index(drop=True).copy()
    if len(hist) <= MIN_HISTORY_HOURS:
        raise ValueError(
            f"Inference history requires > {MIN_HISTORY_HOURS} hours, got {len(hist)}."
        )

    fut = future_weather.sort_values("timestamp_utc").reset_index(drop=True).copy()
    if len(fut) < 24:
        raise ValueError(f"Future weather requires at least 24 hourly rows, got {len(fut)}.")
    fut = fut.iloc[:24].copy()

    # Apply What-If temperature shock consistently
    if abs(temp_delta_f) > 1e-9:
        fut["temp_f"] = fut["temp_f"].astype(float) + temp_delta_f
        fut["apparent_temp_f"] = fut["apparent_temp_f"].astype(float) + temp_delta_f * 1.05

    origin_idx = len(hist) - 1
    origin_ts = pd.Timestamp(hist["timestamp_utc"].iloc[origin_idx])
    if origin_ts.tzinfo is None:
        origin_ts = origin_ts.tz_localize("UTC")

    demand = hist["demand_mw"].to_numpy(dtype=float)
    hist_temp = hist["temp_f"].to_numpy(dtype=float)
    fut_temp = fut["temp_f"].to_numpy(dtype=float)
    combined_temp = np.concatenate([hist_temp[-24:], fut_temp])
    combined_temp_s = pd.Series(combined_temp)
    fut_temp_roll_24 = combined_temp_s.rolling(24, min_periods=1).mean().to_numpy()[-24:]
    fut_temp_ramp_3 = combined_temp_s.diff(3).fillna(0.0).to_numpy()[-24:]

    origin_demand = float(demand[origin_idx])
    origin_roll_24_mean = float(np.mean(demand[-24:]))
    origin_roll_24_std = float(np.std(demand[-24:], ddof=1))
    origin_roll_168_mean = float(np.mean(demand[-168:]))
    origin_roll_168_max = float(np.max(demand[-168:]))

    target_ts = pd.to_datetime(fut["timestamp_utc"], utc=True)
    cal = _calendar_features(target_ts, region.timezone)

    rows: list[dict[str, object]] = []
    for h_idx in range(24):
        h = h_idx + 1
        t_temp = float(fut_temp[h_idx])
        t_hum = float(fut["humidity_pct"].iloc[h_idx])
        cdd = max(t_temp - 65.0, 0.0)
        hdd = max(65.0 - t_temp, 0.0)
        hour_local = float(cal["hour_local"].iloc[h_idx])

        # Target-aligned lags strictly within `hist` (offset = origin_idx + h - lag <= origin_idx)
        lag_24 = float(demand[origin_idx + h - 24])
        lag_48 = float(demand[origin_idx + h - 48])
        lag_168 = float(demand[origin_idx + h - 168])
        lag_336 = float(demand[origin_idx + h - 336])

        row: dict[str, object] = {
            "origin_time_utc": origin_ts,
            "target_time_utc": target_ts.iloc[h_idx],
            "region_id": region.region_id,
            "horizon": float(h),
            "origin_demand_mw": origin_demand,
            "origin_demand_lag_24h": float(demand[origin_idx - 24]),
            "origin_demand_lag_168h": float(demand[origin_idx - 168]),
            "origin_ramp_3h": origin_demand - float(demand[origin_idx - 3]),
            "origin_roll_24h_mean": origin_roll_24_mean,
            "origin_roll_24h_std": origin_roll_24_std,
            "origin_roll_168h_mean": origin_roll_168_mean,
            "origin_roll_168h_max": origin_roll_168_max,
            "demand_recent_ratio": origin_demand / max(origin_roll_168_mean, 1.0),
            "demand_lag_24h": lag_24,
            "demand_lag_48h": lag_48,
            "demand_lag_168h": lag_168,
            "demand_lag_336h": lag_336,
            "demand_same_hour_2wk_mean": 0.5 * (lag_168 + lag_336),
            "temp_f": t_temp,
            "apparent_temp_f": float(fut["apparent_temp_f"].iloc[h_idx]),
            "humidity_pct": t_hum,
            "wind_speed_mph": float(fut["wind_speed_mph"].iloc[h_idx]),
            "solar_radiation_wm2": float(fut["solar_radiation_wm2"].iloc[h_idx]),
            "cdd": cdd,
            "hdd": hdd,
            "cdd_sq": cdd**2,
            "hdd_sq": hdd**2,
            "temp_roll_24h": float(fut_temp_roll_24[h_idx]),
            "temp_ramp_3h": float(fut_temp_ramp_3[h_idx]),
            "temp_delta_vs_origin": t_temp - float(hist_temp[origin_idx]),
            "heat_stress_index": cdd * (t_hum / 100.0),
            "cdd_x_hour_peak": cdd * float(np.exp(-0.5 * ((hour_local - 16.5) / 4.0) ** 2)),
            "hdd_x_hour_morning": hdd * float(np.exp(-0.5 * ((hour_local - 7.5) / 3.5) ** 2)),
        }
        for col in cal.columns:
            row[col] = float(cal[col].iloc[h_idx])
        rows.append(row)

    return pd.DataFrame(rows)
