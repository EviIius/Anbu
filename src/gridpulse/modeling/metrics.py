"""Point and probabilistic forecasting metrics (WAPE, Pinball, Coverage, Winkler, Reliability)."""

from __future__ import annotations

import numpy as np

QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.50, 0.90, 0.95)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (preferred over MAPE for electricity load)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def skill_score(model_mae: float, baseline_mae: float) -> float:
    """Percentage MAE reduction relative to the Seasonal Naive baseline."""
    if baseline_mae <= 0.0:
        return 0.0
    return float(1.0 - (model_mae / baseline_mae))


def pinball_loss(y_true: np.ndarray, y_quantile: np.ndarray, q: float) -> float:
    """Asymmetric quantile (pinball) loss at quantile level q in (0, 1)."""
    diff = y_true - y_quantile
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def mean_pinball_loss(
    y_true: np.ndarray,
    preds_by_q: dict[float, np.ndarray],
) -> float:
    """Average pinball loss across all predicted quantiles."""
    losses = [pinball_loss(y_true, preds, q) for q, preds in preds_by_q.items()]
    return float(np.mean(losses))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical fraction of observations falling within [lower, upper]."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.maximum(upper - lower, 0.0)))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Proper interval score rewarding sharp intervals while penalizing miscoverage."""
    width = np.maximum(upper - lower, 0.0)
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def evaluate_probabilistic_forecast(
    y_true: np.ndarray,
    preds_by_q: dict[float, np.ndarray],
    baseline_mae: float | None = None,
) -> dict[str, float]:
    """Compute the full suite of point and probabilistic forecasting metrics."""
    y_true = np.asarray(y_true, dtype=float)
    p50 = np.asarray(preds_by_q[0.50], dtype=float)
    m_mae = mae(y_true, p50)
    m_rmse = rmse(y_true, p50)
    m_wape = wape(y_true, p50)

    out: dict[str, float] = {
        "mae_mw": round(m_mae, 2),
        "rmse_mw": round(m_rmse, 2),
        "wape_pct": round(m_wape * 100.0, 3),
        "skill_vs_naive_pct": round(
            skill_score(m_mae, baseline_mae) * 100.0 if baseline_mae is not None else 0.0,
            2,
        ),
    }

    if 0.05 in preds_by_q and 0.95 in preds_by_q and 0.10 in preds_by_q and 0.90 in preds_by_q:
        p05 = np.asarray(preds_by_q[0.05], dtype=float)
        p10 = np.asarray(preds_by_q[0.10], dtype=float)
        p90 = np.asarray(preds_by_q[0.90], dtype=float)
        p95 = np.asarray(preds_by_q[0.95], dtype=float)

        out.update(
            {
                "mean_pinball_mw": round(mean_pinball_loss(y_true, preds_by_q), 2),
                "coverage_80_pct": round(interval_coverage(y_true, p10, p90) * 100.0, 2),
                "coverage_90_pct": round(interval_coverage(y_true, p05, p95) * 100.0, 2),
                "width_80_mw": round(mean_interval_width(p10, p90), 1),
                "width_90_mw": round(mean_interval_width(p05, p95), 1),
                "winkler_90_mw": round(winkler_score(y_true, p05, p95, alpha=0.10), 1),
            }
        )
    return out


def calibration_reliability_curve(
    y_true: np.ndarray,
    preds_by_q: dict[float, np.ndarray],
) -> list[dict[str, float]]:
    """Compute nominal vs empirical quantile CDF calibration points."""
    y_true = np.asarray(y_true, dtype=float)
    points: list[dict[str, float]] = []
    for q in sorted(preds_by_q):
        emp = float(np.mean(y_true <= np.asarray(preds_by_q[q], dtype=float)))
        points.append(
            {
                "nominal_quantile": round(q, 3),
                "empirical_quantile": round(emp, 4),
                "calibration_error": round(emp - q, 4),
            }
        )
    return points
