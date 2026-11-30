"""Expanding-window rolling-origin temporal cross-validation with embargo gaps."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Chronological train / calibration / evaluation split with explicit embargo."""

    fold_id: str
    train_end_utc: pd.Timestamp
    cal_start_utc: pd.Timestamp
    cal_end_utc: pd.Timestamp
    eval_start_utc: pd.Timestamp
    eval_end_utc: pd.Timestamp

    def slice_frame(
        self,
        df: pd.DataFrame,
        origin_col: str = "origin_time_utc",
        target_col: str = "target_time_utc",
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Slice supervised dataset ensuring target times never cross into future folds."""
        train = df[df[target_col] <= self.train_end_utc].copy()
        cal = df[
            (df[origin_col] >= self.cal_start_utc) & (df[target_col] <= self.cal_end_utc)
        ].copy()
        ev = df[
            (df[origin_col] >= self.eval_start_utc) & (df[origin_col] <= self.eval_end_utc)
        ].copy()
        return train, cal, ev


def make_rolling_origin_splits(
    df: pd.DataFrame,
    n_cv_folds: int = 4,
    cal_days: int = 21,
    val_days: int = 28,
    test_days: int = 45,
    embargo_hours: int = 24,
    origin_col: str = "origin_time_utc",
) -> tuple[list[TemporalSplit], TemporalSplit]:
    """Create expanding-window rolling-origin CV folds plus a final holdout test split.

    Layout (strictly chronological):
        [ Train_k ] --(24h embargo)--> [ Calibration_k ] --(24h embargo)--> [ Eval_k ]
    where Calibration_k is reserved exclusively for Conformalized Quantile Regression (CQR)
    so empirical coverage on Eval_k is genuinely out-of-sample.
    """
    ts = pd.to_datetime(df[origin_col], utc=True)
    min_ts = ts.min()
    max_ts = ts.max()
    embargo = pd.Timedelta(hours=embargo_hours)

    # Holdout test split at the very end of the timeline
    test_end = max_ts
    test_start = test_end - pd.Timedelta(days=test_days)
    test_cal_end = test_start - embargo
    test_cal_start = test_cal_end - pd.Timedelta(days=cal_days)
    test_train_end = test_cal_start - embargo

    if test_train_end <= min_ts + pd.Timedelta(days=90):
        raise ValueError(
            "Dataset too short for requested CV + holdout horizons. "
            f"Span: {(max_ts - min_ts).days} days."
        )

    holdout_split = TemporalSplit(
        fold_id="holdout_test",
        train_end_utc=test_train_end,
        cal_start_utc=test_cal_start,
        cal_end_utc=test_cal_end,
        eval_start_utc=test_start,
        eval_end_utc=test_end,
    )

    # Expanding-window CV folds strictly preceding the holdout test window
    cv_end_anchor = test_start - embargo
    cv_splits: list[TemporalSplit] = []
    available_cv_days = max(1, int((cv_end_anchor - (min_ts + pd.Timedelta(days=120))).days))
    step_days = max(val_days, available_cv_days // max(n_cv_folds, 1))

    for k in range(n_cv_folds):
        offset_from_anchor = (n_cv_folds - 1 - k) * step_days
        ev_end = cv_end_anchor - pd.Timedelta(days=offset_from_anchor)
        ev_start = ev_end - pd.Timedelta(days=val_days)
        c_end = ev_start - embargo
        c_start = c_end - pd.Timedelta(days=cal_days)
        t_end = c_start - embargo
        if t_end <= min_ts + pd.Timedelta(days=60):
            continue
        cv_splits.append(
            TemporalSplit(
                fold_id=f"cv_fold_{len(cv_splits) + 1}",
                train_end_utc=t_end,
                cal_start_utc=c_start,
                cal_end_utc=c_end,
                eval_start_utc=ev_start,
                eval_end_utc=ev_end,
            )
        )

    if not cv_splits:
        raise ValueError("Unable to construct rolling-origin CV folds from dataset span.")
    return cv_splits, holdout_split
