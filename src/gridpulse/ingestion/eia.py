"""Production U.S. EIA API v2 client for hourly balancing authority grid operations."""

from __future__ import annotations

import logging
import time
from datetime import datetime

import httpx
import pandas as pd

from gridpulse.config import RegionConfig

logger = logging.getLogger(__name__)

EIA_RTO_REGION_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"

TYPE_COLUMN_MAP = {
    "D": "demand_mw",
    "DF": "eia_forecast_mw",
    "NG": "net_generation_mw",
    "TI": "total_interchange_mw",
}


class EIAClient:
    """Paginated, retry-enabled client for EIA API v2 Hourly Electric Grid Monitor."""

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        page_size: int = 5000,
    ) -> None:
        if not api_key:
            raise ValueError(
                "EIA_API_KEY is required for live EIA ingestion. "
                "Register free at https://www.eia.gov/opendata/register.php "
                "or run with --mode sample."
            )
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.page_size = page_size

    def _get_page(
        self,
        client: httpx.Client,
        respondent: str,
        start_iso: str,
        end_iso: str,
        offset: int,
    ) -> dict[str, object]:
        params: list[tuple[str, str | int | float | bool | None]] = [
            ("api_key", self.api_key),
            ("frequency", "hourly"),
            ("data[0]", "value"),
            ("facets[respondent][]", respondent),
            ("facets[type][]", "D"),
            ("facets[type][]", "DF"),
            ("facets[type][]", "NG"),
            ("facets[type][]", "TI"),
            ("start", start_iso),
            ("end", end_iso),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", str(offset)),
            ("length", str(self.page_size)),
        ]
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = client.get(EIA_RTO_REGION_URL, params=params)
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                wait = min(2**attempt, 10)
                logger.warning(
                    "EIA request failed (attempt %d/%d, offset=%d): %s. Retrying in %ds.",
                    attempt,
                    self.max_retries,
                    offset,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"EIA API request failed after {self.max_retries} retries") from last_err

    def fetch_hourly_grid(
        self,
        region: RegionConfig,
        start_utc: datetime,
        end_utc: datetime,
        http_client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Fetch hourly demand, EIA forecast, generation, and interchange in UTC."""
        start_iso = start_utc.strftime("%Y-%m-%dT%H")
        end_iso = end_utc.strftime("%Y-%m-%dT%H")
        records: list[dict[str, object]] = []
        offset = 0

        owned_client = http_client is None
        client = http_client or httpx.Client(timeout=self.timeout_seconds)
        try:
            while True:
                payload = self._get_page(client, region.eia_respondent, start_iso, end_iso, offset)
                response_body = payload.get("response", {})
                if not isinstance(response_body, dict):
                    break
                rows = response_body.get("data", [])
                if not isinstance(rows, list) or not rows:
                    break
                records.extend(rows)
                total = int(response_body.get("total", len(records)))
                offset += len(rows)
                if offset >= total or len(rows) < self.page_size:
                    break
        finally:
            if owned_client:
                client.close()

        return self.normalize_records(records, region.region_id)

    @staticmethod
    def normalize_records(records: list[dict[str, object]], region_id: str) -> pd.DataFrame:
        """Pivot raw EIA long-format rows into a clean wide hourly UTC DataFrame."""
        if not records:
            return pd.DataFrame(
                columns=[
                    "timestamp_utc",
                    "region_id",
                    "demand_mw",
                    "eia_forecast_mw",
                    "net_generation_mw",
                    "total_interchange_mw",
                ]
            )
        raw = pd.DataFrame(records)
        raw["timestamp_utc"] = pd.to_datetime(raw["period"], utc=True, errors="coerce")
        raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
        raw["col"] = raw["type"].map(TYPE_COLUMN_MAP)
        raw = raw.dropna(subset=["timestamp_utc", "col"])

        pivoted = (
            raw.pivot_table(
                index="timestamp_utc",
                columns="col",
                values="value",
                aggfunc="last",
            )
            .reset_index()
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )
        pivoted.columns.name = None
        for col in TYPE_COLUMN_MAP.values():
            if col not in pivoted.columns:
                pivoted[col] = float("nan")
        pivoted["region_id"] = region_id.upper()
        ordered = [
            "timestamp_utc",
            "region_id",
            "demand_mw",
            "eia_forecast_mw",
            "net_generation_mw",
            "total_interchange_mw",
        ]
        return pivoted[ordered]
