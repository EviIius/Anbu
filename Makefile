.PHONY: help install demo ingest train evaluate monitor serve frontend-build lint test ci clean

PYTHON := .venv/bin/python
GRIDPULSE := .venv/bin/gridpulse

help:
	@echo "GridPulse — Probabilistic Electricity Demand Forecasting Platform"
	@echo ""
	@echo "  make install         Create venv and install Python + dev dependencies"
	@echo "  make demo            Run zero-key end-to-end demo pipeline (DUK & ERCO)"
	@echo "  make ingest          Ingest live EIA API v2 + Open-Meteo data (requires EIA_API_KEY)"
	@echo "  make train           Train models, CQR calibrators & MLflow logs (DUK & ERCO)"
	@echo "  make evaluate        Export evaluation JSONs & publication figures"
	@echo "  make monitor         Compute feature & calibration drift reports"
	@echo "  make frontend-build  Build React + Plotly telemetry UI into frontend/dist"
	@echo "  make serve           Start FastAPI server + dashboard at http://localhost:8000"
	@echo "  make lint            Run ruff check, ruff format check, and mypy"
	@echo "  make test            Run pytest with coverage"
	@echo "  make ci              Run full local CI suite"

install:
	uv venv .venv --python 3.12
	uv pip install --python $(PYTHON) -e ".[dev]"

demo:
	$(GRIDPULSE) init-sample --regions DUK,ERCO
	$(GRIDPULSE) train --regions DUK,ERCO --mode sample
	$(GRIDPULSE) monitor --regions DUK,ERCO --mode sample

ingest:
	$(GRIDPULSE) ingest --regions DUK,ERCO --days 730

live-pipeline: ingest
	$(GRIDPULSE) train --regions DUK,ERCO --mode live
	$(GRIDPULSE) monitor --regions DUK,ERCO --mode live

train:
	$(GRIDPULSE) train --regions DUK,ERCO

evaluate:
	$(GRIDPULSE) report --regions DUK,ERCO

monitor:
	$(GRIDPULSE) monitor --regions DUK,ERCO

frontend-build:
	cd frontend && npm ci && npm run build

serve:
	.venv/bin/uvicorn gridpulse.api.main:app --host 0.0.0.0 --port 8000

lint:
	.venv/bin/ruff check src tests
	.venv/bin/ruff format --check src tests
	.venv/bin/mypy src

test:
	.venv/bin/pytest -v --cov=gridpulse --cov-report=term-missing

ci: lint test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
