# GridPulse — Technical Report

## 1. Problem Formulation

Short-term electricity demand forecasting (1–24 hours ahead) underpins unit commitment, spinning-reserve sizing, and wholesale market bidding for regional balancing authorities. Unlike standard point-prediction problems, operational grid dispatch requires **probabilistic prediction intervals** across multiple lead times so operators can quantify reserve risk under extreme weather swings.

GridPulse formulates day-ahead demand forecasting as a **direct multi-horizon probabilistic regression problem**:
- Given forecast origin $t_0$ and lead time $h \in \{1, 2, \dots, 24\}$, predict conditional quantiles $\hat{q}_\tau(y_{t_0+h} \mid \mathcal{F}_{t_0}, \mathbf{w}_{t_0+h})$ for $\tau \in \{0.05, 0.10, 0.50, 0.90, 0.95\}$, yielding:
  - Median point forecast (`P50`)
  - Calibrated **80% prediction interval** (`[P10, P90]`)
  - Calibrated **90% prediction interval** (`[P05, P95]`)

### Multi-Region Design (`DUK` vs. `ERCO`)
Rather than hardcoding a single balancing authority, GridPulse drives all ingestion, feature engineering, modeling, monitoring, and serving from `config/regions.yaml`:
- **Duke Energy Carolinas (`DUK`, `America/New_York`)**: Population-weighted 4-station grid (`CLT` 40%, `RDU` 25%, `GSO` 20%, `GSP` 15%). Exhibits moderate base load (~11–16 GW) with dual summer cooling and winter morning electric-heating peaks.
- **ERCOT (`ERCO`, `America/Chicago`)**: Population-weighted 4-station grid (`DFW` 35%, `IAH` 35%, `SAT` 15%, `AUS` 15%). Exhibits ~4× larger load scale (~40–85 GW) with intense nonlinear afternoon cooling sensitivity.

---

## 2. Data Pipeline & Anti-Leakage Architecture

### Causal Data Cleaning
Raw hourly balancing authority series (EIA API v2 `electricity/rto/region-data/data`: Actual Demand `D`, Day-Ahead Utility Forecast `DF`, Net Generation `NG`, Interchange `TI`) are merged on strict UTC timestamps with population-weighted hourly weather (Open-Meteo Archive/Forecast or public NOAA GHCNh station files).
- Duplicate timestamps are deduplicated keeping latest revision.
- Demand readings outside regional physical bounds are flagged as missing.
- Isolated gaps (up to 3 hours) are imputed strictly via **causal forward-fill** (`ffill(limit=3)`), preventing any future observation from leaking backward into lagged features.

### Strict Forecast-Origin Feature Alignment
At origin $t_0$ and horizon $h \in \{1 \dots 24\}$ ($t = t_0 + h$):
1. **Origin Demand State ($\le t_0$)**: `origin_demand_mw`, `origin_demand_lag_24h`, `origin_demand_lag_168h`, `origin_ramp_3h`, `origin_roll_24h_mean/std`, `origin_roll_168h_mean/max`.
2. **Target-Aligned Demand Lags ($\le t_0$)**: Since $h \le 24$, `demand_lag_24h` ($y_{t_0+h-24}$), `lag_48h`, `lag_168h`, and `lag_336h` are mathematically guaranteed to precede or equal $t_0$.
3. **Thermal Physics & Nonlinearities**: `temp_f`, `apparent_temp_f`, `humidity_pct`, `wind_speed_mph`, `solar_radiation_wm2`, Cooling Degree Days (`CDD = max(T - 65, 0)`), Heating Degree Days (`HDD = max(65 - T, 0)`), `CDD²`, `HDD²`, 24h rolling mean temperature (building thermal inertia), 3h temperature ramp, and hour-of-day thermal interactions (`cdd_x_hour_peak`, `hdd_x_hour_morning`).
4. **Calendar & Cyclical Encodings**: Local timezone cyclical hour/day-of-week/day-of-year harmonics, weekend flag, U.S. federal holiday indicators (`holidays`), and commercial business-hour indicator.

**Automated Verification:** `tests/test_leakage.py` mutates every demand observation strictly after $t_0$ to `999,999 MW` and verifies bitwise equality across all 41 features for origin $t_0$.

---

## 3. Temporal Validation & Model Ladder

GridPulse uses **expanding-window rolling-origin temporal cross-validation** with explicit **24-hour embargo gaps** separating Training, Conformal Calibration, and Evaluation windows:

```text
[   Train_k   ] --(24h embargo)--> [ Calibrate_k (21d) ] --(24h embargo)--> [ Eval_k ]
```

An untouched **45-day chronological holdout window** (`1,080` non-overlapping 1–24h forecasts per region) evaluates five model variants plus the utility Day-Ahead forecast (`DF`):

![Model Benchmark Comparison](figures/model_benchmark_comparison.png)

### Key Analytical Findings
1. **Origin-Anchored Residual Targets Fix Tree Extrapolation Bias**:
   - Initial experiments predicting raw MW directly caused median (`P50`) under-prediction under positive secular load growth because tree leaves cannot extrapolate beyond training extrema.
   - Anchoring the target to `y_residual = target_demand_mw - origin_roll_168h_mean` (strictly $\le t_0$) renders the target trend-stationary across multi-year growth while preserving zero leakage.
2. **Split Conformalized Quantile Regression (CQR) Rescues Tail Coverage**:
   - Raw LightGBM quantile regressors severely under-covered out-of-sample peaks (`DUK`: `70.2%` vs `90%` nominal; `ERCO`: `68.3%` vs `90%` nominal).
   - Computing bucketed Split CQR conformity scores $E_i = \max(\hat{q}_{\alpha/2}(x_i) - y_i,\ y_i - \hat{q}_{1-\alpha/2}(x_i))$ over the chronological 21-day calibration split for horizon buckets (`1–6h`, `7–12h`, `13–24h`) and applying the finite-sample quantile adjustment $Q_{(1-\alpha)(1+1/n)}(E)$ restored empirical coverage to **`89.1%` (`DUK`)** and **`94.4%` (`ERCO`)**, while reducing mean Pinball Loss by **11–12%** and Winkler-90 interval penalty by **17–19%**.
3. **Why Classical SARIMAX Struggled on `ERCO` Shoulder Transitions**:
   - Fitting `SARIMAX(1,0,0)x(1,0,0,24)` on a 60-day trailing summer window (mid-July to mid-September) produced reasonable accuracy on `DUK` (`6.70%` WAPE) but degraded sharply on `ERCO` (`19.08%` WAPE) during October's cooling-to-mild shoulder transition, where summer-estimated quadratic `CDD²` parameters over-extrapolated once temperatures dropped. Multi-season regularized splines (`Ridge`: `3.30%` WAPE) and gradient boosting (`LightGBM+CQR`: `2.77%` WAPE) generalized robustly across seasons.

---

## 4. Horizon Diagnostics & Regional Explainability

![Horizon Error & Coverage Profile](figures/horizon_error_profile.png)

- **Horizon Stability**: Across 1–24 hour lead times, WAPE remains tightly bounded between `2.0%–3.4%`, while horizon-bucketed CQR keeps empirical 90% coverage centered near the `90%` nominal target throughout the day-ahead window.
- **Regional Physics via TreeSHAP**:
  - In `ERCO`, `Afternoon Peak × CDD` is by far the largest demand driver (`6,272 MW` mean |SHAP|), nearly double the 7-day baseline anchor (`3,211 MW`).
  - In `DUK`, `Origin 7d Mean Demand` (`1,032 MW`), `Afternoon Peak × CDD` (`1,001 MW`), and `Heating Degree Days` (`417 MW`) share influence more evenly, reflecting the Carolinas' dual-season heating and cooling climate.

---

## 5. Operational Weather Forecast Sensitivity

Training and evaluating on historical observed/reanalysis weather measures performance under *perfect* weather foresight. In live operations, 24-hour Numerical Weather Prediction (NWP) temperature forecasts typically carry `±1.5°F` to `±3.0°F` error. GridPulse explicitly quantifies this degradation by injecting horizon-scaled Gaussian noise $\epsilon_h \sim \mathcal{N}(0, \sigma^2 \cdot h / 24)$ into all thermal features on the holdout set:

| Region | Weather Noise $\sigma = 0.0^\circ\text{F}$ (Observed) | $\sigma = 1.5^\circ\text{F}$ (Typical NWP) | $\sigma = 3.0^\circ\text{F}$ (Frontal Miss) |
|---|---|---|---|
| **`DUK`** | `2.56%` WAPE · `89.1%` Cov90 | `3.11%` WAPE · `82.7%` Cov90 | `3.97%` WAPE · `77.2%` Cov90 |
| **`ERCO`** | `2.77%` WAPE · `94.4%` Cov90 | `3.04%` WAPE · `92.0%` Cov90 | `3.69%` WAPE · `85.3%` Cov90 |

This sensitivity analysis illustrates a key operational takeaway: under frontal-passage forecast misses (`±3°F`), empirical 90% coverage erodes by `9–12` percentage points — motivating adaptive online CQR recalibration or ensemble NWP weather inputs as a natural v2 extension.

---

## 6. Drift Monitoring & Retraining Policy

Naive covariate drift monitoring in energy forecasting fails because comparing an autumn inference window against an annual reference distribution triggers constant false-positive seasonality alarms. GridPulse implements **seasonally-matched reference windows** ($\pm 35$ calendar days of day-of-year) across `temp_f`, `cdd`, `hdd`, `humidity_pct`, and `origin_demand_mw`:
- **Population Stability Index (`PSI`)** using reference quantile bins (`Warning >= 0.15`, `Critical >= 0.25`)
- **Two-Sample Kolmogorov-Smirnov (`KS`)** statistic and p-value
- **Rolling Performance & Calibration Guardrails**: triggers `RETRAIN_RECOMMENDED` if rolling WAPE exceeds `1.35×` holdout baseline or 90% empirical coverage drops below `82%`.
