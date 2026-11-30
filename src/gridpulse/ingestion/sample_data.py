"""Deterministic, physically realistic sample data generator for DUK and ERCO.

Allows recruiters, CI workflows, and local reviewers to run the complete GridPulse
training, conformal calibration, monitoring, and FastAPI/dashboard stack with zero API keys.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from gridpulse.config import RegionConfig


def generate_sample_panel(
    region: RegionConfig,
    n_days: int = 550,
    end_utc: str = "2026-10-31 23:00:00+00:00",
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate an 18-month hourly demand + weather panel calibrated to real DUK/ERCO physics.

    Features realistic:
    - Seasonal + diurnal weather regimes with multi-day AR(1) heat waves and cold snaps
    - U-shaped Cooling/Heating Degree Day load response with quadratic thermal saturation
    - Building thermal inertia (24h rolling temperature) and humidity/apparent temperature effects
    - Weekday/weekend/U.S. federal holiday profiles and winter bimodal vs summer unimodal peaks
    - Heteroscedastic AR(1) residuals (higher variance at extreme temperatures)
    - Realistic EIA Day-Ahead Forecast (`eia_forecast_mw`) benchmark (~2.3-2.9% WAPE)
    """
    rid = region.region_id.upper()
    rng = np.random.default_rng(seed if seed is not None else (42 if rid == "DUK" else 137))

    end_ts = pd.Timestamp(end_utc)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    n_hours = n_days * 24
    ts_utc = pd.date_range(end=end_ts, periods=n_hours, freq="1h", tz="UTC")
    ts_local = ts_utc.tz_convert(region.timezone)

    hour = ts_local.hour.to_numpy(dtype=float)
    dow = ts_local.dayofweek.to_numpy(dtype=int)
    doy = ts_local.dayofyear.to_numpy(dtype=float)
    is_weekend = (dow >= 5).astype(float)

    years = sorted(set(ts_local.year.tolist()))
    us_holidays = holidays.US(years=years)
    is_holiday = np.array([d.date() in us_holidays for d in ts_local], dtype=float)

    # Regional climate parameters (Carolinas vs Texas)
    if rid == "DUK":
        mean_temp = 60.5
        seasonal_amp = 20.5
        diurnal_amp = 9.0
        synoptic_std = 6.2
        base_rh = 69.0
        wind_base = 7.5
        recent_shift_f = 1.2  # Mild seasonal variation -> HEALTHY
    else:  # ERCO
        mean_temp = 68.5
        seasonal_amp = 21.5
        diurnal_amp = 10.5
        synoptic_std = 7.8
        base_rh = 61.0
        wind_base = 11.2
        recent_shift_f = 8.5  # Late-window heat dome -> triggers realistic drift alert in ERCO

    # Smooth AR(1) synoptic weather regime (multi-day fronts, heat domes, cold snaps)
    synoptic = np.zeros(n_hours)
    phi_syn = 0.985
    innov_scale = synoptic_std * np.sqrt(1 - phi_syn**2)
    for t in range(1, n_hours):
        synoptic[t] = phi_syn * synoptic[t - 1] + rng.normal(0.0, innov_scale)

    # Inject realistic late-window regime anomaly in last 10 days for monitoring realism
    tail_hours = 24 * 10
    ramp = np.linspace(0.0, 1.0, tail_hours)
    synoptic[-tail_hours:] += recent_shift_f * ramp

    # Seasonal + diurnal temperature (peak late July doy ~ 202, peak hour ~ 15:00 local)
    seasonal_temp = mean_temp + seasonal_amp * np.sin(2 * np.pi * (doy - 110.0) / 365.25)
    diurnal_temp = diurnal_amp * np.sin(2 * np.pi * (hour - 9.0) / 24.0)
    temp_f = seasonal_temp + diurnal_temp + synoptic + rng.normal(0.0, 0.9, n_hours)

    # Humidity anti-correlated with diurnal temperature
    humidity_pct = np.clip(
        base_rh - 0.75 * diurnal_temp - 0.25 * synoptic + rng.normal(0.0, 6.0, n_hours),
        18.0,
        98.0,
    )

    # Wind speed (higher in Texas, slight afternoon mix-down peak)
    wind_speed_mph = np.clip(
        wind_base
        + 2.5 * np.sin(2 * np.pi * (hour - 10.0) / 24.0)
        + rng.gamma(shape=2.0, scale=1.6, size=n_hours)
        - 3.2,
        1.0,
        35.0,
    )

    # Shortwave solar radiation (W/m^2)
    daylight = np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 13.0))
    seasonal_solar = 0.68 + 0.32 * np.sin(2 * np.pi * (doy - 80.0) / 365.25)
    cloud_factor = np.clip(1.0 - 0.005 * np.maximum(humidity_pct - 55.0, 0.0), 0.35, 1.0)
    solar_radiation_wm2 = np.clip(
        920.0 * (daylight**1.3) * seasonal_solar * cloud_factor + rng.normal(0.0, 18.0, n_hours),
        0.0,
        1050.0,
    )
    solar_radiation_wm2 = np.where((hour < 6) | (hour > 20), 0.0, solar_radiation_wm2)

    # Apparent temperature (heat index + wind chill proxy)
    heat_boost = np.maximum(temp_f - 78.0, 0.0) * np.maximum(humidity_pct - 45.0, 0.0) * 0.011
    wind_chill = np.maximum(50.0 - temp_f, 0.0) * np.sqrt(wind_speed_mph) * 0.14
    apparent_temp_f = temp_f + heat_boost - wind_chill

    # Thermal physics features driving electricity load
    cdd = np.maximum(temp_f - 65.0, 0.0)
    hdd = np.maximum(65.0 - temp_f, 0.0)
    temp_roll_24h = pd.Series(temp_f).rolling(24, min_periods=1).mean().to_numpy()
    cdd_inertia = np.maximum(temp_roll_24h - 65.0, 0.0)
    hdd_inertia = np.maximum(65.0 - temp_roll_24h, 0.0)

    prof = region.baseline_profile
    scale = prof.base_mw / 11200.0

    # Diurnal shape transitions smoothly from winter bimodal (morning 8am + evening 7pm)
    # to summer unimodal late-afternoon (4pm-6pm)
    summer_weight = np.clip((temp_roll_24h - 52.0) / 26.0, 0.0, 1.0)
    summer_diurnal = 0.18 * np.sin(2 * np.pi * (hour - 10.5) / 24.0) + 0.06 * np.cos(
        4 * np.pi * (hour - 16.5) / 24.0
    )
    winter_diurnal = (
        0.11 * np.exp(-0.5 * ((hour - 8.0) / 2.2) ** 2)
        + 0.14 * np.exp(-0.5 * ((hour - 19.0) / 2.6) ** 2)
        - 0.10 * np.exp(-0.5 * ((hour - 3.0) / 2.4) ** 2)
    )
    diurnal_factor = 1.0 + summer_weight * summer_diurnal + (1.0 - summer_weight) * winter_diurnal

    # Commercial weekday vs weekend/holiday multiplier
    business_hour = ((hour >= 8) & (hour <= 18)).astype(float)
    calendar_mult = 1.0 - (0.065 + 0.045 * business_hour) * np.maximum(is_weekend, is_holiday)

    # Mild secular demand growth (~2% annualized, stronger in Texas data-center/population boom)
    growth_rate = 0.018 if rid == "DUK" else 0.036
    trend_mult = 1.0 + growth_rate * (np.arange(n_hours) / (365.25 * 24.0))

    # Thermal load (MW) with realistic quadratic peak surge & humidity penalty
    cooling_mw = (
        prof.cooling_slope * cdd
        + (prof.cooling_slope * 0.018) * (cdd**2)
        + (prof.cooling_slope * 0.32) * cdd_inertia
        + (prof.cooling_slope * 0.04) * np.maximum(apparent_temp_f - temp_f, 0.0) * (cdd > 0)
    ) * (0.78 + 0.34 * np.exp(-0.5 * ((hour - 16.5) / 4.2) ** 2))

    heating_mw = (
        prof.heating_slope * hdd
        + (prof.heating_slope * 0.014) * (hdd**2)
        + (prof.heating_slope * 0.25) * hdd_inertia
    ) * (0.85 + 0.28 * np.exp(-0.5 * ((hour - 7.5) / 3.8) ** 2))

    # Behind-the-meter solar slightly depresses midday net demand
    btm_solar_mw = (180.0 if rid == "DUK" else 850.0) * (solar_radiation_wm2 / 900.0)

    structural_demand = (
        prof.base_mw * diurnal_factor * calendar_mult + cooling_mw + heating_mw - btm_solar_mw
    ) * trend_mult

    # Heteroscedastic AR(1) operational noise (higher volatility during extreme peaks)
    extreme_stress = 1.0 + 0.045 * np.maximum(cdd - 15.0, 0.0) + 0.055 * np.maximum(hdd - 25.0, 0.0)
    eps = np.zeros(n_hours)
    phi_eps = 0.82
    base_sigma = 240.0 * scale
    for t in range(1, n_hours):
        sig_t = base_sigma * extreme_stress[t] * np.sqrt(1.0 - phi_eps**2)
        eps[t] = phi_eps * eps[t - 1] + rng.normal(0.0, sig_t)

    demand_mw = np.clip(
        structural_demand + eps,
        region.demand_bounds_mw.min + 100.0,
        region.demand_bounds_mw.max - 100.0,
    )

    # Realistic EIA utility Day-Ahead Forecast (DF): strong benchmark (~2.3-2.9% WAPE)
    # with correlated day-ahead forecast errors
    eia_err = np.zeros(n_hours)
    phi_eia = 0.88
    eia_sigma = (0.029 if rid == "DUK" else 0.032) * np.mean(demand_mw)
    for t in range(1, n_hours):
        s_t = eia_sigma * (0.85 + 0.25 * extreme_stress[t]) * np.sqrt(1.0 - phi_eia**2)
        eia_err[t] = phi_eia * eia_err[t - 1] + rng.normal(0.0, s_t)
    eia_forecast_mw = np.clip(
        demand_mw + eia_err,
        region.demand_bounds_mw.min,
        region.demand_bounds_mw.max,
    )

    # Net generation & interchange (ERCOT is mostly isolated; DUK exchanges with neighbors)
    ti_sigma = 650.0 if rid == "DUK" else 180.0
    total_interchange_mw = rng.normal(0.0, ti_sigma, n_hours)
    net_generation_mw = demand_mw + total_interchange_mw + rng.normal(0.0, 60.0 * scale, n_hours)

    return pd.DataFrame(
        {
            "timestamp_utc": ts_utc,
            "region_id": rid,
            "demand_mw": np.round(demand_mw, 1),
            "eia_forecast_mw": np.round(eia_forecast_mw, 1),
            "net_generation_mw": np.round(net_generation_mw, 1),
            "total_interchange_mw": np.round(total_interchange_mw, 1),
            "temp_f": np.round(temp_f, 2),
            "humidity_pct": np.round(humidity_pct, 1),
            "wind_speed_mph": np.round(wind_speed_mph, 2),
            "solar_radiation_wm2": np.round(solar_radiation_wm2, 1),
            "apparent_temp_f": np.round(apparent_temp_f, 2),
        }
    )
