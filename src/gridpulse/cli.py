"""Command-line interface for GridPulse data ingestion, training, monitoring, and serving."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Annotated

import joblib
import typer
import uvicorn

from gridpulse.config import get_region, get_settings
from gridpulse.ingestion.eia import EIAClient
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.ingestion.validation import validate_and_clean_panel
from gridpulse.ingestion.weather import NoaaGhcnhClient, OpenMeteoClient
from gridpulse.modeling.report import generate_all_figures
from gridpulse.modeling.train import train_and_evaluate_region
from gridpulse.monitoring.drift import generate_monitoring_report, save_monitoring_report
from gridpulse.storage import DataMode, GridPulseStore

app = typer.Typer(
    name="gridpulse",
    help="GridPulse — Probabilistic Electricity Demand Forecasting Platform (DUK & ERCO).",
    add_completion=False,
)


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def _parse_regions(regions_csv: str) -> list[str]:
    return [r.strip().upper() for r in regions_csv.split(",") if r.strip()]


@app.command("init-sample")
def init_sample(
    regions: Annotated[str, typer.Option(help="Comma-separated region IDs")] = "DUK,ERCO",
    days: Annotated[int, typer.Option(help="Number of historical days to synthesize")] = 550,
) -> None:
    """Generate and validate the zero-key bundled sample Parquet snapshot."""
    _setup_logging()
    store = GridPulseStore()
    for rid in _parse_regions(regions):
        cfg = get_region(rid)
        raw = generate_sample_panel(cfg, n_days=days)
        clean, report = validate_and_clean_panel(raw, cfg)
        out_path = store.save_panel(clean, rid, mode="sample")
        typer.echo(
            f"[{rid}] Sample snapshot ready: {out_path} ({report.clean_rows:,} hourly rows, passed={report.passed})"
        )


@app.command("ingest")
def ingest(
    regions: Annotated[str, typer.Option(help="Comma-separated region IDs")] = "DUK,ERCO",
    days: Annotated[int, typer.Option(help="Lookback days to ingest")] = 730,
    weather_provider: Annotated[
        str, typer.Option(help="Weather provider: 'open-meteo' or 'noaa'")
    ] = "open-meteo",
) -> None:
    """Ingest live historical EIA API v2 grid demand and multi-station weather."""
    _setup_logging()
    settings = get_settings()
    store = GridPulseStore(settings)
    eia = EIAClient(api_key=settings.eia_api_key)
    wx_client = NoaaGhcnhClient() if weather_provider.lower() == "noaa" else OpenMeteoClient()

    end_utc = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    start_utc = end_utc - timedelta(days=days)

    for rid in _parse_regions(regions):
        cfg = get_region(rid)
        typer.echo(
            f"[{rid}] Fetching EIA API v2 hourly demand ({start_utc.date()} -> {end_utc.date()})..."
        )
        eia_df = eia.fetch_hourly_grid(cfg, start_utc, end_utc)
        eia_df.to_parquet(store.raw_eia_path(rid), index=False, compression="zstd")

        typer.echo(f"[{rid}] Fetching population-weighted weather via {weather_provider}...")
        wx_df = wx_client.fetch_historical(cfg, start_utc, end_utc)
        wx_df.to_parquet(store.raw_weather_path(rid), index=False, compression="zstd")

        merged = eia_df.merge(wx_df, on="timestamp_utc", how="inner")
        clean, report = validate_and_clean_panel(merged, cfg)
        out_path = store.save_panel(clean, rid, mode="live")
        typer.echo(
            f"[{rid}] Saved validated live panel: {out_path} "
            f"({report.clean_rows:,} rows, oob_flagged={report.out_of_bounds_demand_flagged}, passed={report.passed})"
        )


@app.command("train")
def train(
    regions: Annotated[str, typer.Option(help="Comma-separated region IDs")] = "DUK,ERCO",
    mode: Annotated[str, typer.Option(help="Data mode: 'sample' or 'live'")] = "sample",
    tune: Annotated[bool, typer.Option(help="Run Optuna hyperparameter tuning")] = False,
    trials: Annotated[int, typer.Option(help="Optuna trial count when --tune is set")] = 12,
    figures: Annotated[bool, typer.Option(help="Regenerate docs/figures charts")] = True,
) -> None:
    """Train all models, run rolling-origin CV + holdout evaluation, and log to MLflow."""
    _setup_logging()
    data_mode: DataMode = "live" if mode.lower() == "live" else "sample"
    rids = _parse_regions(regions)

    for rid in rids:
        cfg = get_region(rid)
        res = train_and_evaluate_region(
            region=cfg,
            mode=data_mode,
            tune=tune,
            n_optuna_trials=trials,
        )
        cqr = next(b for b in res["holdout_benchmarks"] if b["model"] == "LightGBM Quantile + CQR")
        typer.echo(
            f"[{rid}] Holdout WAPE={cqr['wape_pct']:.2f}% | MAE={cqr['mae_mw']:.1f} MW | "
            f"Skill={cqr['skill_vs_naive_pct']:.1f}% | 90% Cov={cqr['coverage_90_pct']:.1f}%"
        )

    if figures:
        created = generate_all_figures(regions=rids)
        typer.echo(f"Generated {len(created)} portfolio figures in docs/figures/.")


@app.command("report")
def report(
    regions: Annotated[str, typer.Option(help="Comma-separated region IDs")] = "DUK,ERCO",
) -> None:
    """Regenerate publication figures from saved evaluation artifacts."""
    _setup_logging()
    created = generate_all_figures(regions=_parse_regions(regions))
    for path in created:
        typer.echo(f"Wrote {path}")


@app.command("monitor")
def monitor(
    regions: Annotated[str, typer.Option(help="Comma-separated region IDs")] = "DUK,ERCO",
    mode: Annotated[str, typer.Option(help="Data mode: 'sample' or 'live'")] = "sample",
) -> None:
    """Run feature drift (PSI/KS) and rolling calibration monitoring for each region."""
    _setup_logging()
    settings = get_settings()
    store = GridPulseStore(settings)
    data_mode: DataMode = "live" if mode.lower() == "live" else "sample"

    for rid in _parse_regions(regions):
        cfg = get_region(rid)
        bundle_path = settings.resolved_artifacts_dir / "models" / f"{rid.lower()}_bundle.joblib"
        bundle = joblib.load(bundle_path)
        panel = store.load_panel(rid, mode=data_mode)
        mon_report = generate_monitoring_report(
            region=cfg,
            panel=panel,
            model=bundle["model"],
            reference_stats=bundle["reference_stats"],
            baseline_wape_pct=float(bundle["holdout_wape_pct"]),
        )
        out_path = settings.resolved_artifacts_dir / "monitoring" / f"{rid.lower()}_monitoring.json"
        save_monitoring_report(mon_report, out_path)
        typer.echo(
            f"[{rid}] Health={mon_report['health_status']} | "
            f"Recent WAPE={mon_report['summary']['recent_wape_pct']:.2f}% | "
            f"90% Cov={mon_report['summary']['recent_coverage_90_pct']:.1f}% | "
            f"Max PSI={mon_report['summary']['max_psi']:.3f}"
        )


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option(help="Bind host")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Bind port")] = 8000,
    reload: Annotated[bool, typer.Option(help="Enable auto-reload")] = False,
) -> None:
    """Start the GridPulse FastAPI server and telemetry dashboard."""
    uvicorn.run("gridpulse.api.main:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
