"""FastAPI application serving GridPulse REST endpoints and compiled telemetry UI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from gridpulse import __version__
from gridpulse.api.schemas import ForecastResponse, HealthResponse, RegionSummary, WhatIfRequest
from gridpulse.api.service import GridPulseService
from gridpulse.config import find_project_root, get_settings

_service: GridPulseService | None = None


def get_service() -> GridPulseService:
    global _service
    if _service is None:
        _service = GridPulseService()
    return _service


def _frontend_dist_dir() -> Path:
    return find_project_root() / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    svc = get_service()
    svc.load_all()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="GridPulse API",
        description=(
            "Probabilistic 1–24h electricity demand forecasting platform with "
            "Conformalized Quantile Regression (CQR), TreeSHAP attribution, "
            "drift monitoring, and temperature-shock scenario simulation for DUK & ERCO."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        settings = get_settings()
        svc = get_service()
        loaded = svc.load_all()
        return HealthResponse(
            status="ok",
            version=__version__,
            data_mode=settings.data_mode,
            loaded_regions=loaded,
            frontend_built=(_frontend_dist_dir() / "index.html").exists(),
        )

    @app.get("/api/v1/regions", response_model=list[RegionSummary], tags=["Regions"])
    def list_regions() -> list[RegionSummary]:
        return get_service().list_regions()

    @app.get(
        "/api/v1/forecast/{region_id}",
        response_model=ForecastResponse,
        tags=["Forecasting"],
    )
    def get_forecast(region_id: str) -> ForecastResponse:
        try:
            return get_service().forecast_24h(region_id, temp_delta_f=0.0)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post(
        "/api/v1/forecast/{region_id}/what-if",
        response_model=ForecastResponse,
        tags=["Forecasting"],
    )
    def what_if_forecast(region_id: str, payload: WhatIfRequest) -> ForecastResponse:
        try:
            return get_service().forecast_24h(region_id, temp_delta_f=payload.temp_delta_f)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/evaluation/{region_id}", tags=["Evaluation"])
    def get_evaluation(region_id: str) -> dict[str, Any]:
        try:
            return get_service().get_evaluation(region_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/monitoring/{region_id}", tags=["Monitoring"])
    def get_monitoring(region_id: str) -> dict[str, Any]:
        try:
            return get_service().get_monitoring(region_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Mount compiled React/Vite frontend for single-container deployment
    dist_dir = _frontend_dist_dir()
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_root():
        index_file = _frontend_dist_dir() / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return HTMLResponse(
            "<h1>GridPulse API Running</h1>"
            "<p>Build the frontend with <code>make frontend-build</code> or inspect "
            "<a href='/docs'>/docs</a>.</p>"
        )

    return app


app = create_app()
