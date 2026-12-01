"""Zero-key multi-station weather providers (Open-Meteo archive/forecast & NOAA GHCNh)."""

from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Protocol

import httpx
import numpy as np
import pandas as pd

from gridpulse.config import RegionConfig, StationConfig

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NOAA_GHCNH_BASE_URL = (
    "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/by-year"
)

WEATHER_COLUMNS = [
    "temp_f",
    "humidity_pct",
    "wind_speed_mph",
    "solar_radiation_wm2",
    "apparent_temp_f",
]


class WeatherProvider(Protocol):
    """Protocol for region-level weighted hourly weather providers."""

    def fetch_historical(
        self,
        region: RegionConfig,
        start_utc: datetime,
        end_utc: datetime,
    ) -> pd.DataFrame: ...


class OpenMeteoClient:
    """Zero-key Open-Meteo historical archive & live forecast weather client.

    Fetches hourly meteorological series for every station in a balancing authority
    and computes population-weighted regional aggregates in UTC.
    """

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _fetch_station(
        self,
        client: httpx.Client,
        station: StationConfig,
        url: str,
        params: dict[str, str],
    ) -> pd.DataFrame:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            raise ValueError(f"Missing hourly weather payload for station {station.code}")
        df = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(hourly["time"], utc=True),
                "temp_f": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
                "humidity_pct": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
                "wind_speed_mph": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
                "solar_radiation_wm2": pd.to_numeric(
                    hourly["shortwave_radiation"], errors="coerce"
                ),
                "apparent_temp_f": pd.to_numeric(hourly["apparent_temperature"], errors="coerce"),
            }
        )
        return df

    @staticmethod
    def aggregate_stations(
        station_frames: list[tuple[float, pd.DataFrame]],
    ) -> pd.DataFrame:
        """Compute population-weighted average weather across stations on UTC timestamps."""
        if not station_frames:
            raise ValueError("No station DataFrames provided for aggregation.")
        merged: pd.DataFrame | None = None
        total_weight = sum(w for w, _ in station_frames)
        for idx, (weight, frame) in enumerate(station_frames):
            norm_w = weight / total_weight
            renamed = frame.rename(columns={c: f"{c}_{idx}" for c in WEATHER_COLUMNS})
            renamed[f"_w_{idx}"] = norm_w
            if merged is None:
                merged = renamed
            else:
                merged = merged.merge(renamed, on="timestamp_utc", how="outer")

        assert merged is not None
        merged = merged.sort_values("timestamp_utc").reset_index(drop=True)
        out = pd.DataFrame({"timestamp_utc": merged["timestamp_utc"]})
        for col in WEATHER_COLUMNS:
            num = np.zeros(len(merged), dtype=float)
            den = np.zeros(len(merged), dtype=float)
            for idx in range(len(station_frames)):
                vals = merged[f"{col}_{idx}"].to_numpy(dtype=float)
                w = merged[f"_w_{idx}"].to_numpy(dtype=float)
                valid = ~np.isnan(vals)
                num[valid] += vals[valid] * w[valid]
                den[valid] += w[valid]
            out[col] = np.divide(
                num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0
            )
        return out

    def fetch_historical(
        self,
        region: RegionConfig,
        start_utc: datetime,
        end_utc: datetime,
        http_client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Fetch population-weighted historical hourly weather from Open-Meteo Archive."""
        owned = http_client is None
        client = http_client or httpx.Client(timeout=self.timeout_seconds)
        station_frames: list[tuple[float, pd.DataFrame]] = []
        try:
            for station in region.stations:
                params = {
                    "latitude": f"{station.lat:.4f}",
                    "longitude": f"{station.lon:.4f}",
                    "start_date": start_utc.strftime("%Y-%m-%d"),
                    "end_date": end_utc.strftime("%Y-%m-%d"),
                    "hourly": ",".join(
                        [
                            "temperature_2m",
                            "relative_humidity_2m",
                            "wind_speed_10m",
                            "shortwave_radiation",
                            "apparent_temperature",
                        ]
                    ),
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "timezone": "UTC",
                }
                df = self._fetch_station(client, station, OPEN_METEO_ARCHIVE_URL, params)
                station_frames.append((station.weight, df))
        finally:
            if owned:
                client.close()
        return self.aggregate_stations(station_frames)

    def fetch_forecast_24h(
        self,
        region: RegionConfig,
        forecast_days: int = 2,
        http_client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Fetch live hourly weather forecast for real-time 1-24h demand inference."""
        owned = http_client is None
        client = http_client or httpx.Client(timeout=self.timeout_seconds)
        station_frames: list[tuple[float, pd.DataFrame]] = []
        try:
            for station in region.stations:
                params = {
                    "latitude": f"{station.lat:.4f}",
                    "longitude": f"{station.lon:.4f}",
                    "forecast_days": str(forecast_days),
                    "hourly": ",".join(
                        [
                            "temperature_2m",
                            "relative_humidity_2m",
                            "wind_speed_10m",
                            "shortwave_radiation",
                            "apparent_temperature",
                        ]
                    ),
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "timezone": "UTC",
                }
                df = self._fetch_station(client, station, OPEN_METEO_FORECAST_URL, params)
                station_frames.append((station.weight, df))
        finally:
            if owned:
                client.close()
        return self.aggregate_stations(station_frames)


class NoaaGhcnhClient:
    """Official NOAA NCEI Global Historical Climatology Network Hourly (GHCNh) adapter.

    Reads public pipe-separated yearly station files without requiring an API token.
    """

    def __init__(self, timeout_seconds: float = 45.0) -> None:
        self.timeout_seconds = timeout_seconds

    def fetch_historical(
        self,
        region: RegionConfig,
        start_utc: datetime,
        end_utc: datetime,
        http_client: httpx.Client | None = None,
    ) -> pd.DataFrame:
        """Fetch weighted hourly temperature/humidity/wind from NOAA GHCNh public files."""
        years = range(start_utc.year, end_utc.year + 1)
        owned = http_client is None
        client = http_client or httpx.Client(timeout=self.timeout_seconds)
        station_frames: list[tuple[float, pd.DataFrame]] = []
        try:
            for station in region.stations:
                yearly_parts: list[pd.DataFrame] = []
                for year in years:
                    url = f"{NOAA_GHCNH_BASE_URL}/{year}/psv/GHCNh_{station.noaa_station_id}_{year}.psv"
                    resp = client.get(url)
                    if resp.status_code == 404:
                        logger.warning("NOAA GHCNh file not found: %s", url)
                        continue
                    resp.raise_for_status()
                    raw = pd.read_csv(io.StringIO(resp.text), sep="|", low_memory=False)
                    ts = pd.to_datetime(raw["DATE"], utc=True, errors="coerce").dt.floor("h")
                    temp_c = pd.to_numeric(raw.get("temperature"), errors="coerce")
                    temp_f = temp_c * 9.0 / 5.0 + 32.0
                    rh = pd.to_numeric(raw.get("relative_humidity"), errors="coerce")
                    wind_ms = pd.to_numeric(raw.get("wind_speed"), errors="coerce")
                    wind_mph = wind_ms * 2.23694
                    part = (
                        pd.DataFrame(
                            {
                                "timestamp_utc": ts,
                                "temp_f": temp_f,
                                "humidity_pct": rh,
                                "wind_speed_mph": wind_mph,
                                "solar_radiation_wm2": np.nan,
                                "apparent_temp_f": temp_f,
                            }
                        )
                        .dropna(subset=["timestamp_utc"])
                        .groupby("timestamp_utc", as_index=False)
                        .mean()
                    )
                    yearly_parts.append(part)
                if yearly_parts:
                    st_df = pd.concat(yearly_parts, ignore_index=True)
                    start_ts = pd.to_datetime(start_utc, utc=True)
                    end_ts = pd.to_datetime(end_utc, utc=True)
                    st_df = st_df[
                        (st_df["timestamp_utc"] >= start_ts) & (st_df["timestamp_utc"] <= end_ts)
                    ]
                    station_frames.append((station.weight, st_df))
        finally:
            if owned:
                client.close()
        return OpenMeteoClient.aggregate_stations(station_frames)
