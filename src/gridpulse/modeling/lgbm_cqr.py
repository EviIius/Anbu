"""Multi-quantile LightGBM with Split Conformalized Quantile Regression (CQR) & Optuna tuning."""

from __future__ import annotations

import logging
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from gridpulse.features.pipeline import FEATURE_COLUMNS
from gridpulse.modeling.baselines import _enforce_quantile_order, horizon_bucket
from gridpulse.modeling.metrics import QUANTILES, pinball_loss

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 350,
    "learning_rate": 0.045,
    "num_leaves": 47,
    "min_child_samples": 35,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def tune_lgbm_hyperparameters(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_trials: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fast Optuna hyperparameter search inside a temporal train/val split."""
    x_tr = train_df[FEATURE_COLUMNS]
    y_tr = train_df["target_demand_mw"].to_numpy(dtype=float) - train_df[
        "origin_roll_168h_mean"
    ].to_numpy(dtype=float)
    x_va = val_df[FEATURE_COLUMNS]
    y_va = val_df["target_demand_mw"].to_numpy(dtype=float) - val_df[
        "origin_roll_168h_mean"
    ].to_numpy(dtype=float)

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "objective": "quantile",
            "alpha": 0.50,
            "n_estimators": trial.suggest_int("n_estimators", 200, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 23, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 70),
            "subsample": trial.suggest_float("subsample", 0.7, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.2, 10.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(x_tr, y_tr)
        preds = model.predict(x_va)
        return pinball_loss(y_va, np.asarray(preds, dtype=float), 0.50)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(DEFAULT_LGBM_PARAMS)
    best.update(study.best_params)
    return best


class LightGBMCQRModel:
    """Probabilistic multi-quantile LightGBM with Split CQR calibration.

    1. Anchors target demand relative to `origin_roll_168h_mean` (strictly <= t_0) so
       tree-based quantile regressors remain trend-stationary under secular load growth.
    2. Fits independent LightGBM quantile regressors at q in {0.05, 0.10, 0.50, 0.90, 0.95}.
    3. Calibrates symmetric additive CQR adjustments q_{1-alpha} on a held-out chronological
       calibration split per horizon bucket (`h01_06`, `h07_12`, `h13_24`) to provide
       finite-sample distribution-free coverage guarantees.
    4. Enforces monotonic non-crossing quantiles across every predicted row.
    """

    name = "LightGBM Quantile + CQR"
    anchor_column = "origin_roll_168h_mean"

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params: dict[str, Any] = {**DEFAULT_LGBM_PARAMS, **(params or {})}
        self.models_: dict[float, lgb.LGBMRegressor] = {}
        self.cqr_offsets_: dict[str, dict[str, float]] = {}
        self.feature_columns_: list[str] = list(FEATURE_COLUMNS)

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> LightGBMCQRModel:
        """Fit all quantile models on anchored residuals in train_df, then calibrate CQR on cal_df."""
        x_train = train_df[self.feature_columns_]
        y_residual = train_df["target_demand_mw"].to_numpy(dtype=float) - train_df[
            self.anchor_column
        ].to_numpy(dtype=float)

        self.models_ = {}
        for q in QUANTILES:
            model_params = dict(self.params)
            model_params["objective"] = "quantile"
            model_params["alpha"] = q
            model = lgb.LGBMRegressor(**model_params)
            model.fit(x_train, y_residual)
            self.models_[q] = model

        self.calibrate(cal_df)
        return self

    def calibrate(self, cal_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        """Compute Split CQR conformity quantiles per horizon bucket on chronological cal_df."""
        raw = self.predict_quantiles(cal_df, apply_cqr=False)
        y_cal = cal_df["target_demand_mw"].to_numpy(dtype=float)
        buckets = cal_df["horizon"].map(horizon_bucket).to_numpy()

        self.cqr_offsets_ = {}
        for b in ("h01_06", "h07_12", "h13_24"):
            mask = buckets == b
            if int(np.sum(mask)) < 10:
                mask = np.ones(len(cal_df), dtype=bool)
            yb = y_cal[mask]
            n = len(yb)

            # Conformity score E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
            e80 = np.maximum(raw[0.10][mask] - yb, yb - raw[0.90][mask])
            e90 = np.maximum(raw[0.05][mask] - yb, yb - raw[0.95][mask])

            level80 = min(1.0, 0.80 * (1.0 + 1.0 / n))
            level90 = min(1.0, 0.90 * (1.0 + 1.0 / n))

            q_adj_80 = float(np.quantile(e80, level80, method="higher"))
            q_adj_90 = float(np.quantile(e90, level90, method="higher"))

            self.cqr_offsets_[b] = {
                "adj_80": round(q_adj_80, 3),
                "adj_90": round(q_adj_90, 3),
                "n_cal": float(n),
            }
        return self.cqr_offsets_

    def predict_quantiles(
        self,
        df: pd.DataFrame,
        apply_cqr: bool = True,
    ) -> dict[float, np.ndarray]:
        """Predict non-crossing quantiles, optionally applying CQR calibration offsets."""
        x = df[self.feature_columns_]
        anchor = df[self.anchor_column].to_numpy(dtype=float)
        raw: dict[float, np.ndarray] = {
            q: anchor + np.asarray(self.models_[q].predict(x), dtype=float) for q in QUANTILES
        }
        raw = _enforce_quantile_order(raw)
        if not apply_cqr or not self.cqr_offsets_:
            return raw

        calibrated = {q: arr.copy() for q, arr in raw.items()}
        buckets = df["horizon"].map(horizon_bucket).to_numpy()
        for b, offsets in self.cqr_offsets_.items():
            mask = buckets == b
            if not np.any(mask):
                continue
            adj80 = offsets["adj_80"]
            adj90 = offsets["adj_90"]
            calibrated[0.10][mask] -= adj80
            calibrated[0.90][mask] += adj80
            calibrated[0.05][mask] -= adj90
            calibrated[0.95][mask] += adj90

        return _enforce_quantile_order(calibrated)

    @property
    def median_model(self) -> lgb.LGBMRegressor:
        return self.models_[0.50]
