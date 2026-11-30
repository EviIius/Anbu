"""Pydantic request and response schemas for the GridPulse REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    version: str
    data_mode: str
    loaded_regions: list[str]
    frontend_built: bool


class StationInfo(BaseModel):
    code: str
    name: str
    weight: float
    lat: float
    lon: float


class RegionSummary(BaseModel):
    region_id: str
    name: str
    short_name: str
    timezone: str
    description: str
    stations: list[StationInfo]
    model_version: str | None = None
    holdout_wape_pct: float | None = None
    holdout_coverage_90_pct: float | None = None
    health_status: str | None = None
    data_summary: dict[str, Any] = Field(default_factory=dict)


class HistoryPoint(BaseModel):
    timestamp_utc: str
    timestamp_local: str
    demand_mw: float
    temp_f: float


class ForecastPoint(BaseModel):
    timestamp_utc: str
    timestamp_local: str
    horizon: int
    p05_mw: float
    p10_mw: float
    p50_mw: float
    p90_mw: float
    p95_mw: float
    actual_mw: float | None = None
    eia_forecast_mw: float | None = None
    temp_f: float
    cdd: float
    hdd: float


class ShapDriver(BaseModel):
    feature: str
    label: str
    feature_value: float
    shap_mw: float


class PeakSummary(BaseModel):
    peak_p50_mw: float
    peak_p95_mw: float
    peak_hour_local: str
    peak_temp_f: float
    baseline_peak_p50_mw: float
    peak_delta_mw: float
    peak_delta_pct: float
    avg_interval_90_width_mw: float


class ForecastResponse(BaseModel):
    region_id: str
    region_name: str
    timezone: str
    model_version: str
    data_mode: str
    origin_time_utc: str
    origin_time_local: str
    temp_delta_f: float
    peak_summary: PeakSummary
    peak_shap_drivers: list[ShapDriver]
    history_48h: list[HistoryPoint]
    forecast_24h: list[ForecastPoint]


class WhatIfRequest(BaseModel):
    temp_delta_f: float = Field(
        default=0.0,
        ge=-15.0,
        le=15.0,
        description="Uniform temperature shock in °F applied across the next 24 forecast hours.",
    )
