"""Mocked HTTP tests for EIA API v2, Open-Meteo, NOAA GHCNh clients, and CLI commands."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from gridpulse.cli import app as cli_app
from gridpulse.config import Settings, get_region
from gridpulse.ingestion.eia import EIAClient
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.ingestion.weather import NoaaGhcnhClient, OpenMeteoClient
from gridpulse.storage import GridPulseStore


def test_eia_client_requires_api_key() -> None:
    with pytest.raises(ValueError, match="EIA_API_KEY"):
        EIAClient(api_key="")


def test_eia_client_paginates_and_retries_transient_error() -> None:
    region = get_region("DUK")
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params.get("offset", "0"))
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="Temporary outage")
        if offset == 0:
            return httpx.Response(
                200,
                json={
                    "response": {
                        "total": 4,
                        "data": [
                            {"period": "2026-06-01T00", "type": "D", "value": 12000},
                            {"period": "2026-06-01T00", "type": "DF", "value": 12100},
                        ],
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "response": {
                    "total": 4,
                    "data": [
                        {"period": "2026-06-01T01", "type": "D", "value": 11800},
                        {"period": "2026-06-01T01", "type": "NG", "value": 11900},
                    ],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    client = EIAClient(api_key="test-key", max_retries=2, page_size=2)
    with httpx.Client(transport=transport) as http_client:
        df = client.fetch_hourly_grid(
            region,
            start_utc=datetime(2026, 6, 1, 0, tzinfo=UTC),
            end_utc=datetime(2026, 6, 1, 2, tzinfo=UTC),
            http_client=http_client,
        )

    assert attempts["count"] == 3  # 1 failed retry + 2 pages
    assert len(df) == 2
    assert df.loc[0, "demand_mw"] == pytest.approx(12000.0)
    assert df.loc[1, "net_generation_mw"] == pytest.approx(11900.0)


def test_open_meteo_historical_and_forecast_mocked() -> None:
    region = get_region("DUK")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "hourly": {
                    "time": ["2026-06-01T00:00", "2026-06-01T01:00"],
                    "temperature_2m": [75.0, 74.0],
                    "relative_humidity_2m": [65.0, 68.0],
                    "wind_speed_10m": [6.0, 5.5],
                    "shortwave_radiation": [0.0, 0.0],
                    "apparent_temperature": [76.0, 75.0],
                }
            },
        )

    om = OpenMeteoClient()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        hist = om.fetch_historical(
            region,
            start_utc=datetime(2026, 6, 1, 0, tzinfo=UTC),
            end_utc=datetime(2026, 6, 1, 2, tzinfo=UTC),
            http_client=http_client,
        )
        fc = om.fetch_forecast_24h(region, forecast_days=1, http_client=http_client)

    assert len(hist) == 2
    assert len(fc) == 2
    assert hist.loc[0, "temp_f"] == pytest.approx(75.0)
    assert fc.loc[1, "humidity_pct"] == pytest.approx(68.0)


def test_noaa_ghcnh_adapter_parses_psv_and_handles_404() -> None:
    region = get_region("ERCO")
    psv_body = (
        "DATE|temperature|relative_humidity|wind_speed\n"
        "2026-06-01T00:00:00|25.0|50.0|4.0\n"
        "2026-06-01T01:00:00|24.0|55.0|3.5\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "USW00013904" in str(request.url):
            return httpx.Response(404)
        return httpx.Response(200, text=psv_body)

    noaa = NoaaGhcnhClient()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        df = noaa.fetch_historical(
            region,
            start_utc=datetime(2026, 6, 1, 0, tzinfo=UTC),
            end_utc=datetime(2026, 6, 1, 2, tzinfo=UTC),
            http_client=http_client,
        )

    assert len(df) == 2
    # 25°C == 77°F
    assert df.loc[0, "temp_f"] == pytest.approx(77.0)
    assert df.loc[0, "humidity_pct"] == pytest.approx(50.0)


def test_storage_duckdb_summary_and_fallback(tmp_path: Path) -> None:
    settings = Settings(
        GRIDPULSE_DATA_MODE="live",
        GRIDPULSE_DATA_DIR=tmp_path / "data",
        GRIDPULSE_ARTIFACTS_DIR=tmp_path / "artifacts",
    )
    store = GridPulseStore(settings)
    region = get_region("DUK")
    panel = generate_sample_panel(region, n_days=10, seed=9)
    store.save_panel(panel, "DUK", mode="sample")

    # Live mode should transparently fall back to sample when live panel is absent
    loaded = store.load_panel("DUK", mode="live")
    assert len(loaded) == len(panel)

    summary = store.query_panel_summary("DUK", mode="live")
    assert summary["row_count"] == len(panel)
    assert summary["data_source_mode"] == "sample"
    assert float(summary["peak_demand_mw"]) > float(summary["min_demand_mw"])


def test_cli_init_sample_and_help(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        GRIDPULSE_DATA_MODE="sample",
        GRIDPULSE_DATA_DIR=tmp_path / "data",
        GRIDPULSE_ARTIFACTS_DIR=tmp_path / "artifacts",
    )
    monkeypatch.setattr("gridpulse.storage.get_settings", lambda: settings)

    runner = CliRunner()
    res_help = runner.invoke(cli_app, ["--help"])
    assert res_help.exit_code == 0
    assert "GridPulse" in res_help.stdout

    res_init = runner.invoke(cli_app, ["init-sample", "--regions", "DUK", "--days", "15"])
    assert res_init.exit_code == 0
    assert (tmp_path / "data" / "sample" / "duk_hourly_panel.parquet").exists()
