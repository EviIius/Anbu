"""Baseline and classical statistical forecasting models for rigorous benchmarking."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from gridpulse.config import RegionConfig
from gridpulse.features.pipeline import FEATURE_COLUMNS
from gridpulse.modeling.metrics import QUANTILES

logger = logging.getLogger(__name__)


def horizon_bucket(h: int | float) -> str:
    """Group 1-24h horizons into short/medium/day-ahead conformal buckets."""
    hv = int(round(float(h)))
    if hv <= 6:
        return "h01_06"
    if hv <= 12:
        return "h07_12"
    return "h13_24"


def _enforce_quantile_order(preds: dict[float, np.ndarray]) -> dict[float, np.ndarray]:
    """Prevent quantile crossing via row-wise sorting across quantile levels."""
    qs = sorted(preds)
    mat = np.column_stack([preds[q] for q in qs])
    mat.sort(axis=1)
    return {q: mat[:, idx] for idx, q in enumerate(qs)}


class SeasonalNaiveModel:
    """Lag-168h (same hour last week) baseline with empirical residual quantiles."""

    name = "Seasonal Naive (Lag 168h)"

    def __init__(self) -> None:
        self.residual_quantiles_: dict[str, dict[float, float]] = {}

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> SeasonalNaiveModel:
        source = cal_df if len(cal_df) >= 48 else train_df
        resid = source["target_demand_mw"].to_numpy(dtype=float) - source[
            "demand_lag_168h"
        ].to_numpy(dtype=float)
        buckets = source["horizon"].map(horizon_bucket).to_numpy()
        self.residual_quantiles_ = {}
        for b in ("h01_06", "h07_12", "h13_24"):
            b_res = resid[buckets == b]
            if len(b_res) < 10:
                b_res = resid
            self.residual_quantiles_[b] = {q: float(np.quantile(b_res, q)) for q in QUANTILES}
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> dict[float, np.ndarray]:
        base = df["demand_lag_168h"].to_numpy(dtype=float)
        buckets = df["horizon"].map(horizon_bucket).to_numpy()
        preds: dict[float, np.ndarray] = {q: np.empty(len(df), dtype=float) for q in QUANTILES}
        for b in ("h01_06", "h07_12", "h13_24"):
            mask = buckets == b
            if not np.any(mask):
                continue
            for q in QUANTILES:
                offset = 0.0 if q == 0.50 else self.residual_quantiles_[b][q]
                preds[q][mask] = base[mask] + offset
        return _enforce_quantile_order(preds)


class RidgeSplineModel:
    """Regularized linear model with B-spline temperature response + split conformal intervals."""

    name = "Ridge + Weather Splines"

    def __init__(self, alpha: float = 25.0) -> None:
        self.alpha = alpha
        self.pipeline_: Pipeline | None = None
        self.conformal_radius_: dict[str, dict[float, float]] = {}

    def _build_pipeline(self) -> Pipeline:
        spline_cols = ["temp_f", "temp_roll_24h"]
        other_cols = [c for c in FEATURE_COLUMNS if c not in spline_cols]
        pre = ColumnTransformer(
            transformers=[
                (
                    "temp_splines",
                    SplineTransformer(n_knots=6, degree=3, include_bias=False),
                    spline_cols,
                ),
                ("num", StandardScaler(), other_cols),
            ],
            remainder="drop",
        )
        return Pipeline([("pre", pre), ("ridge", Ridge(alpha=self.alpha))])

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> RidgeSplineModel:
        self.pipeline_ = self._build_pipeline()
        self.pipeline_.fit(train_df[FEATURE_COLUMNS], train_df["target_demand_mw"].to_numpy())

        cal_pred = self.pipeline_.predict(cal_df[FEATURE_COLUMNS])
        abs_err = np.abs(cal_df["target_demand_mw"].to_numpy(dtype=float) - cal_pred)
        buckets = cal_df["horizon"].map(horizon_bucket).to_numpy()

        self.conformal_radius_ = {}
        for b in ("h01_06", "h07_12", "h13_24"):
            b_err = abs_err[buckets == b]
            if len(b_err) < 10:
                b_err = abs_err
            n = len(b_err)
            q80 = float(np.quantile(b_err, min(1.0, 0.80 * (1.0 + 1.0 / n)), method="higher"))
            q90 = float(np.quantile(b_err, min(1.0, 0.90 * (1.0 + 1.0 / n)), method="higher"))
            self.conformal_radius_[b] = {0.80: q80, 0.90: q90}
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> dict[float, np.ndarray]:
        assert self.pipeline_ is not None
        p50 = self.pipeline_.predict(df[FEATURE_COLUMNS]).astype(float)
        buckets = df["horizon"].map(horizon_bucket).to_numpy()
        preds: dict[float, np.ndarray] = {
            0.05: np.empty(len(df), dtype=float),
            0.10: np.empty(len(df), dtype=float),
            0.50: p50.copy(),
            0.90: np.empty(len(df), dtype=float),
            0.95: np.empty(len(df), dtype=float),
        }
        for b in ("h01_06", "h07_12", "h13_24"):
            mask = buckets == b
            if not np.any(mask):
                continue
            r80 = self.conformal_radius_[b][0.80]
            r90 = self.conformal_radius_[b][0.90]
            preds[0.10][mask] = p50[mask] - r80
            preds[0.90][mask] = p50[mask] + r80
            preds[0.05][mask] = p50[mask] - r90
            preds[0.95][mask] = p50[mask] + r90
        return _enforce_quantile_order(preds)


class SarimaxBenchmarkModel:
    """Classical SARIMAX(1,0,0)x(1,0,0,24) state-space model with weather/calendar exog.

    Fits parameters on trailing hourly training history and runs filtered rolling-origin
    1-24h forecasts with analytical Gaussian prediction intervals (fast CPU execution).
    """

    name = "SARIMAX + Weather Exog"

    def __init__(self, train_window_days: int = 60) -> None:
        self.train_window_days = train_window_days

    @staticmethod
    def _build_exog(panel: pd.DataFrame, timezone: str) -> pd.DataFrame:
        ts_local = pd.to_datetime(panel["timestamp_utc"], utc=True).dt.tz_convert(timezone)
        hour = ts_local.dt.hour.to_numpy(dtype=float)
        dow = ts_local.dt.dayofweek.to_numpy(dtype=float)
        temp = panel["temp_f"].to_numpy(dtype=float)
        cdd = np.maximum(temp - 65.0, 0.0)
        hdd = np.maximum(65.0 - temp, 0.0)
        return pd.DataFrame(
            {
                "const": 1.0,
                "cdd": cdd,
                "hdd": hdd,
                "cdd_sq": cdd**2,
                "hdd_sq": hdd**2,
                "is_weekend": (dow >= 5).astype(float),
                "hour_sin1": np.sin(2.0 * np.pi * hour / 24.0),
                "hour_cos1": np.cos(2.0 * np.pi * hour / 24.0),
                "hour_sin2": np.sin(4.0 * np.pi * hour / 24.0),
                "hour_cos2": np.cos(4.0 * np.pi * hour / 24.0),
            },
            index=panel.index,
        )

    def forecast_over_eval_origins(
        self,
        panel: pd.DataFrame,
        eval_df: pd.DataFrame,
        region: RegionConfig,
        train_end_utc: pd.Timestamp,
    ) -> dict[float, np.ndarray]:
        """Fit SARIMAX strictly <= train_end_utc and roll 1-24h forecasts across eval_df origins."""
        work = panel.sort_values("timestamp_utc").reset_index(drop=True).copy()
        work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)
        exog_all = self._build_exog(work, region.timezone)

        train_start_utc = train_end_utc - pd.Timedelta(days=self.train_window_days)
        train_mask = (work["timestamp_utc"] >= train_start_utc) & (
            work["timestamp_utc"] <= train_end_utc
        )
        y_train = work.loc[train_mask, "demand_mw"].to_numpy(dtype=float)
        x_train = exog_all.loc[train_mask].to_numpy(dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                y_train,
                exog=x_train,
                order=(1, 0, 0),
                seasonal_order=(1, 0, 0, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=50)

        # Precompute lookup map from UTC timestamp -> index in panel
        ts_to_idx = {ts: idx for idx, ts in enumerate(work["timestamp_utc"])}
        origins = sorted(eval_df["origin_time_utc"].unique())

        # Cache per-origin 24-step forecasts using state-space `.apply()` (no re-fitting!)
        origin_forecasts: dict[pd.Timestamp, dict[float, np.ndarray]] = {}
        z80 = 1.28155
        z90 = 1.64485

        for orig_ts in origins:
            orig_idx = ts_to_idx.get(pd.Timestamp(orig_ts))
            if orig_idx is None or orig_idx + 24 >= len(work):
                continue
            hist_start = max(0, orig_idx - 24 * 14)
            y_hist = work["demand_mw"].iloc[hist_start : orig_idx + 1].to_numpy(dtype=float)
            x_hist = exog_all.iloc[hist_start : orig_idx + 1].to_numpy(dtype=float)
            x_fut = exog_all.iloc[orig_idx + 1 : orig_idx + 25].to_numpy(dtype=float)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                filtered = res.apply(y_hist, exog=x_hist)
                fc = filtered.get_forecast(steps=24, exog=x_fut)
                mean = np.asarray(fc.predicted_mean, dtype=float)
                se = np.sqrt(np.maximum(np.asarray(fc.var_pred_mean, dtype=float), 1.0))

            origin_forecasts[pd.Timestamp(orig_ts)] = {
                0.05: mean - z90 * se,
                0.10: mean - z80 * se,
                0.50: mean,
                0.90: mean + z80 * se,
                0.95: mean + z90 * se,
            }

        # Align predictions back to eval_df row order
        n_rows = len(eval_df)
        out: dict[float, np.ndarray] = {q: np.empty(n_rows, dtype=float) for q in QUANTILES}
        for i, row in enumerate(eval_df.itertuples(index=False)):
            orig_ts = pd.Timestamp(row.origin_time_utc)
            h_idx = int(round(float(row.horizon))) - 1
            fc_map = origin_forecasts[orig_ts]
            for q in QUANTILES:
                out[q][i] = fc_map[q][h_idx]
        return _enforce_quantile_order(out)
