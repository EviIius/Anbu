"""Data quality checks, UTC normalization, and leak-safe gap handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from gridpulse.config import RegionConfig

REQUIRED_PANEL_COLUMNS = {
    "timestamp_utc",
    "region_id",
    "demand_mw",
    "temp_f",
    "humidity_pct",
    "wind_speed_mph",
    "solar_radiation_wm2",
    "apparent_temp_f",
}


class ValidationReport(BaseModel):
    """Structured audit summary produced for every ingested regional panel."""

    region_id: str
    raw_rows: int
    clean_rows: int
    duplicate_timestamps_removed: int
    out_of_bounds_demand_flagged: int
    missing_hours_filled: int
    missing_demand_rate: float
    passed: bool
    warnings: list[str]


def validate_and_clean_panel(
    df: pd.DataFrame,
    region: RegionConfig,
    max_ffill_hours: int = 3,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate schema, enforce UTC hourly continuity, and clean anomalies without future leakage.

    Crucially, missing values are handled exclusively with causal forward-fill (`ffill(limit=...)`)
    rather than centered interpolation so no future information can bleed backward in time.
    """
    missing_cols = REQUIRED_PANEL_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Panel missing required columns: {sorted(missing_cols)}")

    raw_rows = len(df)
    if raw_rows == 0:
        raise ValueError(f"Empty DataFrame provided for region {region.region_id}")

    work = df.copy()
    work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp_utc"])

    before_dedup = len(work)
    work = work.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")
    duplicates_removed = before_dedup - len(work)

    # Reindex to strict hourly UTC grid
    full_index = pd.date_range(
        start=work["timestamp_utc"].min(),
        end=work["timestamp_utc"].max(),
        freq="1h",
        tz="UTC",
    )
    work = work.set_index("timestamp_utc").reindex(full_index)
    work.index.name = "timestamp_utc"
    work = work.reset_index()
    work["region_id"] = region.region_id

    # Flag physically impossible demand values before causal filling
    demand = pd.to_numeric(work["demand_mw"], errors="coerce")
    oob_mask = (demand < region.demand_bounds_mw.min) | (demand > region.demand_bounds_mw.max)
    oob_count = int(oob_mask.sum())
    demand = demand.mask(oob_mask, np.nan)
    work["demand_mw"] = demand

    missing_before = int(work["demand_mw"].isna().sum())
    missing_demand_rate = float(missing_before / max(len(work), 1))

    # Strict causal forward-fill only (never bfill or centered linear interpolation!)
    numeric_cols = [
        c
        for c in [
            "demand_mw",
            "eia_forecast_mw",
            "net_generation_mw",
            "total_interchange_mw",
            "temp_f",
            "humidity_pct",
            "wind_speed_mph",
            "solar_radiation_wm2",
            "apparent_temp_f",
        ]
        if c in work.columns
    ]
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").ffill(limit=max_ffill_hours)

    # Drop any leading rows still missing required fields after short causal ffill
    work = work.dropna(subset=["demand_mw", "temp_f"]).reset_index(drop=True)
    missing_after = int(work["demand_mw"].isna().sum())
    filled = max(0, missing_before - missing_after)

    warnings: list[str] = []
    if oob_count > 0:
        warnings.append(
            f"Flagged {oob_count} demand readings outside [{region.demand_bounds_mw.min:.0f}, "
            f"{region.demand_bounds_mw.max:.0f}] MW."
        )
    if missing_demand_rate > 0.02:
        warnings.append(f"Elevated missing demand rate: {missing_demand_rate:.2%}.")

    passed = (
        len(work) > 0
        and missing_demand_rate < 0.05
        and work["timestamp_utc"].is_monotonic_increasing
    )

    report = ValidationReport(
        region_id=region.region_id,
        raw_rows=raw_rows,
        clean_rows=len(work),
        duplicate_timestamps_removed=duplicates_removed,
        out_of_bounds_demand_flagged=oob_count,
        missing_hours_filled=filled,
        missing_demand_rate=round(missing_demand_rate, 6),
        passed=passed,
        warnings=warnings,
    )
    return work, report
