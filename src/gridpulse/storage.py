"""Parquet persistence and DuckDB analytical storage layer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd

from gridpulse.config import Settings, get_settings

DataMode = Literal["sample", "live"]


class GridPulseStore:
    """Manages partitioned Parquet datasets and DuckDB analytical queries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.data_dir = self.settings.resolved_data_dir
        self.sample_dir = self.data_dir / "sample"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.artifacts_dir = self.settings.resolved_artifacts_dir

        for directory in (self.sample_dir, self.raw_dir, self.processed_dir, self.artifacts_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def panel_path(self, region_id: str, mode: DataMode = "sample") -> Path:
        """Return canonical Parquet path for the hourly demand + weather panel."""
        rid = region_id.upper()
        if mode == "sample":
            return self.sample_dir / f"{rid.lower()}_hourly_panel.parquet"
        return self.processed_dir / f"{rid.lower()}_hourly_panel.parquet"

    def raw_eia_path(self, region_id: str) -> Path:
        return self.raw_dir / f"{region_id.lower()}_eia.parquet"

    def raw_weather_path(self, region_id: str) -> Path:
        return self.raw_dir / f"{region_id.lower()}_weather.parquet"

    def save_panel(self, df: pd.DataFrame, region_id: str, mode: DataMode = "sample") -> Path:
        """Write an hourly panel DataFrame to compressed Parquet with sorted UTC timestamps."""
        out = df.copy()
        out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
        out = (
            out.sort_values("timestamp_utc")
            .drop_duplicates(subset=["timestamp_utc"])
            .reset_index(drop=True)
        )
        path = self.panel_path(region_id, mode=mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False, compression="zstd")
        return path

    def load_panel(self, region_id: str, mode: DataMode | None = None) -> pd.DataFrame:
        """Load hourly panel for a region, falling back from live to sample if requested."""
        effective_mode: DataMode = mode or self.settings.data_mode
        path = self.panel_path(region_id, mode=effective_mode)
        if not path.exists() and effective_mode == "live":
            fallback = self.panel_path(region_id, mode="sample")
            if fallback.exists():
                path = fallback
        if not path.exists():
            raise FileNotFoundError(
                f"Hourly panel not found at {path}. Run `gridpulse init-sample` or `gridpulse ingest`."
            )
        df = pd.read_parquet(path)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        return df.sort_values("timestamp_utc").reset_index(drop=True)

    def query_panel_summary(
        self, region_id: str, mode: DataMode | None = None
    ) -> dict[str, object]:
        """Run an analytical DuckDB aggregation directly over the Parquet panel."""
        effective_mode: DataMode = mode or self.settings.data_mode
        path = self.panel_path(region_id, mode=effective_mode)
        if not path.exists():
            path = self.panel_path(region_id, mode="sample")
        con = duckdb.connect(database=":memory:")
        try:
            row = con.execute(
                """
                SELECT
                    COUNT(*)::BIGINT AS row_count,
                    MIN(timestamp_utc) AS start_utc,
                    MAX(timestamp_utc) AS end_utc,
                    ROUND(AVG(demand_mw), 1) AS mean_demand_mw,
                    ROUND(MAX(demand_mw), 1) AS peak_demand_mw,
                    ROUND(MIN(demand_mw), 1) AS min_demand_mw,
                    ROUND(AVG(temp_f), 1) AS mean_temp_f
                FROM read_parquet(?)
                """,
                [str(path)],
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return {}
        return {
            "row_count": int(row[0]),
            "start_utc": str(row[1]),
            "end_utc": str(row[2]),
            "mean_demand_mw": float(row[3]),
            "peak_demand_mw": float(row[4]),
            "min_demand_mw": float(row[5]),
            "mean_temp_f": float(row[6]),
            "data_source_mode": effective_mode
            if path == self.panel_path(region_id, effective_mode)
            else "sample",
        }
