# GridPulse — Probabilistic Electricity Demand Forecasting Platform

[![GridPulse CI](https://github.com/EviIius/Anbu/actions/workflows/ci.yml/badge.svg)](https://github.com/EviIius/Anbu/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-92%25-2dd4bf)](#quality--testing)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM + CQR](https://img.shields.io/badge/Uncertainty-Optuna%20%2B%20Split%20CQR-38BDF8)](#why-conformalized-uncertainty-matters)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](#license)

> **Business Question:** Can a reproducible, region-agnostic ML platform forecast regional electricity demand **1–24 hours ahead** with **calibrated 80% and 90% prediction intervals**, beat classical baselines and utility benchmarks without temporal leakage, and automatically flag distribution shift when weather or load regimes change?

![GridPulse Multi-Region Probabilistic Forecasts](docs/figures/hero_forecast_comparison.png)

---

## Key Results (45-Day Untouched Chronological Holdout)

GridPulse is evaluated across **two distinct U.S. balancing authorities** through a single config-driven architecture:
- **`DUK` (Duke Energy Carolinas)** — compact NC/SC regional grid with dual humid-summer cooling and winter morning heating ramps.
- **`ERCO` (ERCOT — Texas)** — standalone Texas interconnection with extreme cooling-driven peaks and asymmetric tail risk.

On an untouched 45-day chronological holdout window (1,080 non-overlapping 1–24h forecasts per region), **Optuna-tuned, origin-anchored LightGBM Quantile Regression + Split Conformalized Quantile Regression (CQR)** achieves:
- **84.3% MAE reduction** over Seasonal Naive on `DUK` (**2.52% WAPE**, beating the EIA Day-Ahead benchmark at **3.06% WAPE**) while lifting 90% empirical interval coverage from **74.4% (raw GBDT) to 88.4% (CQR)** and cutting Winkler-90 penalty by **12.8%**.
- **75.7% MAE reduction** over Seasonal Naive on `ERCO` (**2.67% WAPE**, beating the EIA Day-Ahead benchmark at **2.85% WAPE**) while lifting 90% empirical interval coverage from **74.2% (raw GBDT) to 95.2% (CQR)** and cutting Winkler-90 penalty by **10.5%**.

### Duke Energy Carolinas (`DUK`) — Holdout Benchmark Table

| Model | Family | WAPE (%) | MAE (MW) | Skill vs. Naive | Pinball (MW) | 80% Cov | 90% Cov | Winkler-90 (MW) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM Quantile + CQR (Prod)** | **Optuna GBDT + Conformal** | **2.52%** | **345.7** | **+84.3%** | **89.0** | **78.6%** | **88.4%** | **2,111.8** |
| LightGBM Quantile (Raw) | Optuna GBDT Quantile | 2.52% | 345.7 | +84.3% | 97.6 | 52.9% | 74.4% | 2,420.9 |
| Ridge + Weather Splines | Linear / Spline | 2.61% | 358.0 | +83.7% | 88.2 | 70.0% | 81.3% | 1,939.8 |
| EIA Day-Ahead Forecast (`DF`) | Utility Benchmark | 3.06% | 419.4 | +81.0% | — | — | — | — |
| SARIMAX + Weather Exog | Classical State-Space | 6.70% | 919.8 | +58.2% | 292.4 | 67.7% | 77.0% | 8,796.8 |
| Seasonal Naive (Lag 168h) | Baseline | 16.04% | 2,201.0 | 0.0% | 587.9 | 90.8% | 97.1% | 14,049.7 |

### ERCOT (`ERCO`) — Holdout Benchmark Table

| Model | Family | WAPE (%) | MAE (MW) | Skill vs. Naive | Pinball (MW) | 80% Cov | 90% Cov | Winkler-90 (MW) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM Quantile + CQR (Prod)** | **Optuna GBDT + Conformal** | **2.67%** | **1,468.2** | **+75.7%** | **373.3** | **85.7%** | **95.2%** | **8,961.7** |
| LightGBM Quantile (Raw) | Optuna GBDT Quantile | 2.67% | 1,468.2 | +75.7% | 412.7 | 50.3% | 74.2% | 10,015.7 |
| EIA Day-Ahead Forecast (`DF`) | Utility Benchmark | 2.85% | 1,566.2 | +74.0% | — | — | — | — |
| Ridge + Weather Splines | Linear / Spline | 3.30% | 1,812.1 | +70.0% | 424.3 | 89.4% | 96.9% | 9,043.2 |
| Seasonal Naive (Lag 168h) | Baseline | 10.99% | 6,030.6 | 0.0% | 1,567.1 | 81.7% | 91.4% | 36,128.5 |
| SARIMAX + Weather Exog | Classical State-Space | 19.08% | 10,471.3 | -73.6% | 4,538.9 | 66.3% | 74.4% | 169,117.4 |

> *Note: Metrics above are generated reproducibly from the bundled 18-month zero-key demo snapshot (`make demo` with `--tune`). Switching to live multi-year U.S. EIA API v2 + Open-Meteo/NOAA history requires only adding a free `EIA_API_KEY` to `.env` and running `make live-pipeline` — all figures and evaluation JSONs regenerate automatically.*

---

## Interactive Telemetry Dashboard

GridPulse serves both its FastAPI REST endpoints (`/api/v1/*`, `/docs`) and a compiled **React + TypeScript + Plotly.js** telemetry dashboard from a **single container**:

### Forecast Fan Chart, Peak SHAP Drivers & Live What-If Temperature Shock Simulator
![GridPulse Forecast & What-If Simulator UI](docs/figures/ui_forecast_dashboard.png)

### Drift & Calibration Health Monitor (Seasonally-Matched PSI / KS & Rolling Coverage)
![GridPulse Drift & Health Monitor UI](docs/figures/ui_monitoring_dashboard.png)

---

## Why Conformalized Uncertainty Matters

Grid dispatch decisions face **asymmetric risk**: under-forecasting an afternoon peak forces expensive emergency peaker-plant dispatch or reliability alerts, whereas over-forecasting carries reserve-holding costs. A single point forecast hides that risk.

Raw quantile gradient boosting systematically **under-covers** out-of-sample electricity peaks (`74.4%` on `DUK` and `74.2%` on `ERCO` for a nominal `90%` interval). GridPulse applies **horizon-bucketed Split Conformalized Quantile Regression (CQR)** on a strictly chronological calibration window (`1–6h`, `7–12h`, `13–24h`) with non-crossing monotonicity guarantees, pulling empirical tail coverage back onto the ideal calibration diagonal while lowering Pinball Loss and Winkler-90 scores:

![Quantile Calibration Reliability](docs/figures/calibration_reliability.png)

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["External & Demo Sources"]
        EIA["EIA API v2 (D, DF, NG, TI)"]
        WX["Open-Meteo / NOAA GHCNh (4 Stations/Region)"]
        SAMPLE["Zero-Key Sample Snapshot (DUK & ERCO)"]
    end

    subgraph Data["Analytical Data Layer"]
        VAL["Causal Validation & UTC Normalization"]
        STORE["Zstd Parquet + DuckDB SQL Views"]
    end

    subgraph ML["Leak-Free Modeling & MLOps"]
        FEAT["Forecast-Origin Feature Pipeline (1-24h)"]
        CV["Rolling-Origin Temporal CV + 24h Embargo"]
        MOD["Naive · Ridge · SARIMAX · Optuna LightGBM + CQR"]
        MLF["MLflow Tracking & Model Bundles"]
    end

    subgraph Serving["Single-Container Serving & Monitoring"]
        API["FastAPI (/api/v1/* + /what-if Simulator)"]
        UI["React + Plotly Telemetry Dashboard (/)"]
        MON["Seasonally-Matched Drift Monitor (PSI, KS, WAPE)"]
    end

    EIA --> VAL
    WX --> VAL
    SAMPLE --> STORE
    VAL --> STORE
    STORE --> FEAT
    FEAT --> CV
    CV --> MOD
    MOD --> MLF
    MLF --> API
    STORE --> API
    API --> UI
    API --> MON
    STORE --> MON
    MON -.->|"Retrain Policy"| MOD
```

---

## Methodology & Engineering Highlights

1. **Zero-Leakage Multi-Horizon Formulation (`tests/test_leakage.py`)**:
   - Every demand feature at forecast origin $t_0$ and horizon $h \in \{1 \dots 24\}$ strictly references timestamps $\le t_0$ (`origin_demand_mw`, `origin_roll_168h_mean`, `demand_lag_24h` where $t_0 + h - 24 \le t_0$, `lag_48h`, `lag_168h`, `lag_336h`).
   - An automated anti-leakage test mutates all demand values strictly after $t_0$ to `999,999 MW` and asserts **bitwise equality** of the feature matrix at origin $t_0$.
   - Missing hourly readings are handled strictly via causal forward-fill (`ffill(limit=3)`), never centered interpolation or backward-fill.
2. **Origin-Anchored Residual Targets for Trend Stationarity**:
   - Standard tree models cannot extrapolate secular demand growth. `LightGBMCQRModel` predicts residuals relative to `origin_roll_168h_mean` (strictly $\le t_0$) and re-anchors predictions at inference time, eliminating multi-year level drift while preserving zero leakage.
3. **Interactive What-If Temperature Shock Simulator**:
   - `POST /api/v1/forecast/{region}/what-if` perturbs regional temperatures by `-15°F` to `+15°F`, consistently recomputing Cooling/Heating Degree Days (`CDD`/`HDD`), quadratic thermal saturation, 24h thermal inertia, ramps, and peak-hour TreeSHAP drivers in real time.
4. **Seasonally-Matched Drift & Calibration Monitor**:
   - Compares rolling 10-day inference distributions against day-of-year matched ($\pm 35$ days) training reference windows via **PSI** and two-sample **KS tests**, paired with rolling WAPE and 80%/90% empirical coverage floors to emit explicit `HEALTHY` / `WARNING` / `RETRAIN_RECOMMENDED` triggers.
5. **Explainability & Regional Physics**:
   - Global and peak-hour **TreeSHAP** attribution reveals how Texas (`ERCO`) is overwhelmingly dominated by afternoon cooling degree days (`6,004 MW` mean |SHAP|), whereas the Carolinas (`DUK`) balance summer cooling (`976 MW`) with substantial winter heating sensitivity (`409 MW`).

![Global TreeSHAP Drivers](docs/figures/shap_feature_drivers.png)

> For full mathematical details, horizon diagnostics, NWP weather-error sensitivity, and classical SARIMAX failure analysis, see the **[Technical Report](docs/technical_report.md)**.

---

## Honest Limitations & Trade-Offs

- **Weather Reanalysis vs. Operational NWP Error**: Historical training uses observed/reanalysis weather rather than archived historical 24h NWP forecast runs. GridPulse explicitly quantifies this gap via a weather-noise sensitivity experiment in the evaluation suite ($\pm 1.5^\circ\text{F}$ raises `DUK` WAPE from `2.52%` to `3.09%`, and `ERCO` from `2.67%` to `2.98%`).
- **Extreme Tail Black Swans**: Conformal intervals guarantee marginal finite-sample coverage under approximate exchangeability, not once-in-a-century compounding grid outages (e.g., 2021 Winter Storm Uri generation trips).
- **Right-Sized Infrastructure**: Uses DuckDB + Zstd Parquet + local SQLite MLflow + a single FastAPI container rather than Kafka/Kubernetes, keeping CPU runtime fast, tests deterministic, and cloud hosting compatible with free/hobby tiers.

---

## Quickstart

### Option 1 — One-Command Local Demo (Zero API Keys)

```bash
make install          # Create Python 3.12 .venv via uv & install deps
make demo             # Build sample snapshots, train DUK & ERCO, run drift monitor
make frontend-build   # Compile React + Plotly UI into frontend/dist
make serve            # Launch dashboard + API at http://localhost:8000
```

Open:
- **Telemetry Dashboard & What-If Simulator:** `http://localhost:8000`
- **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

### Option 2 — Docker Compose (Single Container)

```bash
docker compose up --build
# Optional: launch MLflow experiment UI on port 5000
docker compose --profile mlflow up
```

### Option 3 — Live U.S. EIA API v2 + Open-Meteo / NOAA Ingestion

1. Register a free API key at [eia.gov/opendata](https://www.eia.gov/opendata/register.php).
2. Configure `.env`:
   ```bash
   cp .env.example .env
   # Set EIA_API_KEY=<your_key> and GRIDPULSE_DATA_MODE=live
   ```
3. Run the live ingestion, training, figure generation, and monitoring pipeline:
   ```bash
   make live-pipeline
   ```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service status, active data mode, loaded regions |
| `GET` | `/api/v1/regions` | Balancing authority metadata, weighted stations, DuckDB summary |
| `GET` | `/api/v1/forecast/{region}` | 48h history + 24h P05/P10/P50/P90/P95 forecast + EIA benchmark + Peak SHAP |
| `POST` | `/api/v1/forecast/{region}/what-if` | Live temperature shock scenario (`{"temp_delta_f": 6.0}`) |
| `GET` | `/api/v1/evaluation/{region}` | Full model ladder, horizon profile, calibration curves, SHAP & noise sensitivity |
| `GET` | `/api/v1/monitoring/{region}` | Health status, PSI/KS drift table, rolling daily WAPE & coverage |

---

## Cloud Deployment (Render / Fly.io)

GridPulse ships with single-container production configs:
- **Render:** Connect repo and deploy using [render.yaml](render.yaml) (multi-stage Dockerfile builds UI and pre-warms demo models).
- **Fly.io:** Run `fly launch --config fly.toml --copy-config` and `fly deploy`.

## Quality & Testing

```bash
make ci   # Runs ruff check, ruff format --check, mypy, and pytest (92% coverage)
```

## License

MIT