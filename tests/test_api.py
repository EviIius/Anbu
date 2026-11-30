"""FastAPI endpoint contract and What-If temperature shock tests."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from gridpulse.api import main as api_main
from gridpulse.api.service import GridPulseService
from gridpulse.config import Settings, get_region
from gridpulse.features.pipeline import DRIFT_MONITOR_FEATURES, build_supervised_dataset
from gridpulse.ingestion.sample_data import generate_sample_panel
from gridpulse.modeling.lgbm_cqr import LightGBMCQRModel
from gridpulse.monitoring.drift import generate_monitoring_report, save_monitoring_report
from gridpulse.storage import GridPulseStore


@pytest.fixture()
def isolated_api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create a fast self-contained API client that works even on fresh CI checkouts."""
    data_dir = tmp_path / "data"
    artifacts_dir = tmp_path / "artifacts"
    settings = Settings(
        GRIDPULSE_DATA_MODE="sample",
        GRIDPULSE_DATA_DIR=data_dir,
        GRIDPULSE_ARTIFACTS_DIR=artifacts_dir,
    )
    store = GridPulseStore(settings)

    for rid in ("DUK", "ERCO"):
        region = get_region(rid)
        panel = generate_sample_panel(region, n_days=75, seed=31 if rid == "DUK" else 37)
        store.save_panel(panel, rid, mode="sample")

        sup = build_supervised_dataset(panel, region=region, origin_stride_hours=24)
        split_idx = int(len(sup) * 0.75)
        tr_df = sup.iloc[:split_idx].copy()
        cal_df = sup.iloc[split_idx:].copy()

        model = LightGBMCQRModel(
            params={"n_estimators": 40, "num_leaves": 15, "learning_rate": 0.1}
        ).fit(tr_df, cal_df)

        ref_stats = {f: tr_df[f].to_numpy(dtype=float).tolist() for f in DRIFT_MONITOR_FEATURES}
        models_dir = artifacts_dir / "models"
        evals_dir = artifacts_dir / "evaluations"
        mon_dir = artifacts_dir / "monitoring"
        models_dir.mkdir(parents=True, exist_ok=True)
        evals_dir.mkdir(parents=True, exist_ok=True)
        mon_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "region_id": rid,
                "model_version": f"v1-{rid.lower()}-test",
                "data_mode": "sample",
                "model": model,
                "cqr_offsets": model.cqr_offsets_,
                "reference_stats": ref_stats,
                "holdout_wape_pct": 2.6,
                "holdout_coverage_90_pct": 90.0,
            },
            models_dir / f"{rid.lower()}_bundle.joblib",
        )
        (evals_dir / f"{rid.lower()}_evaluation.json").write_text(
            json.dumps(
                {
                    "region_id": rid,
                    "region_name": region.name,
                    "holdout_benchmarks": [
                        {"model": "Seasonal Naive (Lag 168h)", "wape_pct": 12.0},
                        {"model": "Ridge + Weather Splines", "wape_pct": 3.1},
                        {"model": "SARIMAX + Weather Exog", "wape_pct": 6.5},
                        {"model": "LightGBM Quantile (Raw)", "wape_pct": 2.6},
                        {"model": "LightGBM Quantile + CQR", "wape_pct": 2.6},
                    ],
                }
            ),
            encoding="utf-8",
        )
        mon = generate_monitoring_report(
            region=region,
            panel=panel,
            model=model,
            reference_stats=ref_stats,
            baseline_wape_pct=2.6,
            lookback_days=14,
            drift_window_days=7,
        )
        save_monitoring_report(mon, mon_dir / f"{rid.lower()}_monitoring.json")

    svc = GridPulseService(settings=settings)
    monkeypatch.setattr(api_main, "_service", svc)
    app = api_main.create_app()
    with TestClient(app) as client:
        yield client


def test_api_endpoints_and_what_if_contract(isolated_api_client: TestClient) -> None:
    client = isolated_api_client

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert {"DUK", "ERCO"}.issubset(set(body["loaded_regions"]))

    regions = client.get("/api/v1/regions")
    assert regions.status_code == 200
    assert {"DUK", "ERCO"}.issubset({r["region_id"] for r in regions.json()})

    fc_duk = client.get("/api/v1/forecast/DUK")
    assert fc_duk.status_code == 200
    fc_data = fc_duk.json()
    assert len(fc_data["history_48h"]) == 48
    assert len(fc_data["forecast_24h"]) == 24
    assert len(fc_data["peak_shap_drivers"]) >= 3
    for pt in fc_data["forecast_24h"]:
        assert pt["p05_mw"] <= pt["p10_mw"] <= pt["p50_mw"] <= pt["p90_mw"] <= pt["p95_mw"]

    shock = client.post("/api/v1/forecast/ERCO/what-if", json={"temp_delta_f": 8.0})
    assert shock.status_code == 200
    shock_data = shock.json()
    assert shock_data["temp_delta_f"] == 8.0
    assert len(shock_data["forecast_24h"]) == 24

    ev = client.get("/api/v1/evaluation/DUK")
    assert ev.status_code == 200
    assert len(ev.json()["holdout_benchmarks"]) >= 5

    mon = client.get("/api/v1/monitoring/ERCO")
    assert mon.status_code == 200
    assert mon.json()["health_status"] in {"HEALTHY", "WARNING", "RETRAIN_RECOMMENDED"}

    missing = client.get("/api/v1/forecast/NOT_A_REGION")
    assert missing.status_code == 404
