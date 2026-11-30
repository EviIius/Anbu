"""Typed configuration settings and multi-region registry for GridPulse."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root() -> Path:
    """Resolve repository root directory reliably across CLI, API, and tests."""
    cwd = Path.cwd()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "config" / "regions.yaml").exists():
            return candidate
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "config" / "regions.yaml").exists():
        return pkg_root
    return cwd


class StationConfig(BaseModel):
    """Representative weather station contributing to a balancing authority."""

    code: str
    name: str
    noaa_station_id: str
    lat: float
    lon: float
    weight: float = Field(gt=0.0, le=1.0)


class DemandBounds(BaseModel):
    """Physically plausible hourly electricity demand bounds (MW)."""

    min: float = Field(gt=0.0)
    max: float = Field(gt=0.0)


class BaselineProfile(BaseModel):
    """Reference physical parameters used for sample-data generation and sanity checks."""

    base_mw: float
    summer_peak_mw: float
    winter_peak_mw: float
    cooling_slope: float
    heating_slope: float


class MonitoringThresholds(BaseModel):
    """Drift and calibration alert thresholds for automated retraining decisions."""

    psi_warning: float = 0.15
    psi_critical: float = 0.25
    wape_degradation_ratio: float = 1.35
    min_coverage_90: float = 0.82
    min_coverage_80: float = 0.72


class RegionConfig(BaseModel):
    """Full metadata and configuration for a U.S. electricity balancing authority."""

    region_id: str
    name: str
    short_name: str
    eia_respondent: str
    timezone: str
    description: str
    demand_bounds_mw: DemandBounds
    baseline_profile: BaselineProfile
    monitoring: MonitoringThresholds
    stations: list[StationConfig]

    @field_validator("stations")
    @classmethod
    def weights_sum_to_one(cls, stations: list[StationConfig]) -> list[StationConfig]:
        total = sum(s.weight for s in stations)
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"Station weights must sum to 1.0, got {total:.4f}")
        return stations


class Settings(BaseSettings):
    """Runtime environment settings for GridPulse."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    eia_api_key: str = Field(default="", alias="EIA_API_KEY")
    data_mode: Literal["sample", "live"] = Field(default="sample", alias="GRIDPULSE_DATA_MODE")
    data_dir: Path = Field(default=Path("data"), alias="GRIDPULSE_DATA_DIR")
    artifacts_dir: Path = Field(default=Path("artifacts"), alias="GRIDPULSE_ARTIFACTS_DIR")
    docs_figures_dir: Path = Field(default=Path("docs/figures"), alias="GRIDPULSE_DOCS_FIGURES_DIR")
    mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI")
    log_level: str = Field(default="INFO", alias="GRIDPULSE_LOG_LEVEL")

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return find_project_root() / path

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_artifacts_dir(self) -> Path:
        return self.resolve_path(self.artifacts_dir)

    @property
    def resolved_figures_dir(self) -> Path:
        return self.resolve_path(self.docs_figures_dir)

    @property
    def config_path(self) -> Path:
        return find_project_root() / "config" / "regions.yaml"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()


@lru_cache(maxsize=1)
def load_regions(config_path: Path | None = None) -> dict[str, RegionConfig]:
    """Load and validate balancing authority configs from regions.yaml."""
    path = config_path or get_settings().config_path
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    regions_raw = raw.get("regions", {})
    return {rid.upper(): RegionConfig(**cfg) for rid, cfg in regions_raw.items()}


def get_region(region_id: str, config_path: Path | None = None) -> RegionConfig:
    """Look up a single RegionConfig by ID (case-insensitive)."""
    regions = load_regions(config_path)
    key = region_id.upper()
    if key not in regions:
        available = ", ".join(sorted(regions))
        raise KeyError(f"Unknown region '{region_id}'. Available regions: {available}")
    return regions[key]
