"""Publication-grade figure generator for README, technical report, and portfolio showcase."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gridpulse.config import Settings, get_settings

# Clean dark-editorial telemetry palette
BG_DARK = "#0B1220"
PANEL_DARK = "#111A2E"
GRID_COLOR = "#1F2C44"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
CYAN = "#38BDF8"
TEAL = "#2DD4BF"
AMBER = "#F59E0B"
ROSE = "#FB7185"
VIOLET = "#A78BFA"


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_DARK,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.65,
            "font.family": "DejaVu Sans",
            "legend.facecolor": PANEL_DARK,
            "legend.edgecolor": GRID_COLOR,
            "legend.labelcolor": TEXT_PRIMARY,
        }
    )


def _load_evaluations(settings: Settings, regions: list[str]) -> dict[str, dict[str, Any]]:
    evals: dict[str, dict[str, Any]] = {}
    for rid in regions:
        path = settings.resolved_artifacts_dir / "evaluations" / f"{rid.lower()}_evaluation.json"
        if path.exists():
            evals[rid.upper()] = json.loads(path.read_text(encoding="utf-8"))
    return evals


def generate_all_figures(
    regions: list[str] | None = None,
    settings: Settings | None = None,
) -> list[Path]:
    """Generate all high-DPI portfolio charts from persisted evaluation JSON artifacts."""
    cfg = settings or get_settings()
    rids = [r.upper() for r in (regions or ["DUK", "ERCO"])]
    evals = _load_evaluations(cfg, rids)
    if not evals:
        raise FileNotFoundError("No evaluation JSONs found. Run `gridpulse train` first.")

    out_dir = cfg.resolved_figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_theme()

    created: list[Path] = []
    created.append(_plot_hero_forecasts(evals, out_dir / "hero_forecast_comparison.png"))
    created.append(_plot_model_benchmarks(evals, out_dir / "model_benchmark_comparison.png"))
    created.append(_plot_calibration_reliability(evals, out_dir / "calibration_reliability.png"))
    created.append(_plot_horizon_profiles(evals, out_dir / "horizon_error_profile.png"))
    created.append(_plot_shap_drivers(evals, out_dir / "shap_feature_drivers.png"))
    return created


def _plot_hero_forecasts(evals: dict[str, dict[str, Any]], out_path: Path) -> Path:
    rids = list(evals.keys())
    fig, axes = plt.subplots(len(rids), 1, figsize=(13, 4.4 * len(rids)), sharex=False)
    if len(rids) == 1:
        axes = [axes]

    for ax, rid in zip(axes, rids, strict=False):
        ev = evals[rid]
        prev = ev["holdout_preview"]
        x = np.arange(len(prev))
        actual = np.array([r["actual_mw"] for r in prev]) / 1000.0
        p05 = np.array([r["p05_mw"] for r in prev]) / 1000.0
        p10 = np.array([r["p10_mw"] for r in prev]) / 1000.0
        p50 = np.array([r["p50_mw"] for r in prev]) / 1000.0
        p90 = np.array([r["p90_mw"] for r in prev]) / 1000.0
        p95 = np.array([r["p95_mw"] for r in prev]) / 1000.0
        eia = np.array([r["eia_forecast_mw"] or np.nan for r in prev]) / 1000.0

        cqr_row = next(
            b for b in ev["holdout_benchmarks"] if b["model"] == "LightGBM Quantile + CQR"
        )

        ax.fill_between(
            x, p05, p95, color=CYAN, alpha=0.16, label="90% Conformal Interval (P05–P95)"
        )
        ax.fill_between(
            x, p10, p90, color=CYAN, alpha=0.30, label="80% Conformal Interval (P10–P90)"
        )
        ax.plot(x, p50, color=CYAN, linewidth=2.1, label="GridPulse Median (P50)")
        if not np.all(np.isnan(eia)):
            ax.plot(
                x,
                eia,
                color=AMBER,
                linewidth=1.4,
                linestyle="--",
                alpha=0.85,
                label="EIA Day-Ahead (DF)",
            )
        ax.plot(x, actual, color=TEXT_PRIMARY, linewidth=1.7, label="Actual Demand")

        # Day-boundary markers every 24h
        for boundary in range(24, len(prev), 24):
            ax.axvline(boundary, color=TEXT_MUTED, linestyle=":", linewidth=0.9, alpha=0.45)

        step = max(1, len(prev) // 8)
        ticks = list(range(0, len(prev), step))
        labels = [prev[i]["timestamp_local"][5:] for i in ticks]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("Demand (GW)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{ev['region_name']} ({rid}) — Holdout 24h Probabilistic Forecasts  |  "
            f"WAPE: {cqr_row['wape_pct']:.2f}%  •  90% Coverage: {cqr_row['coverage_90_pct']:.1f}%",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
            loc="left",
        )
        ax.grid(True)
        ax.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)

    fig.suptitle(
        "GridPulse — Multi-Region Probabilistic Electricity Demand Forecasts (Holdout Test)",
        fontsize=14,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_model_benchmarks(evals: dict[str, dict[str, Any]], out_path: Path) -> Path:
    rids = list(evals.keys())
    fig, axes = plt.subplots(1, len(rids), figsize=(6.8 * len(rids), 4.8))
    if len(rids) == 1:
        axes = [axes]

    for ax, rid in zip(axes, rids, strict=False):
        benches = sorted(
            evals[rid]["holdout_benchmarks"], key=lambda b: b["wape_pct"], reverse=True
        )
        names = [b["model"].replace(" (Lag 168h)", "\n(Lag 168h)") for b in benches]
        wapes = [b["wape_pct"] for b in benches]
        colors = [
            TEAL
            if "CQR" in b["model"]
            else AMBER
            if "EIA" in b["model"]
            else CYAN
            if "Raw" in b["model"]
            else "#475569"
            for b in benches
        ]
        bars = ax.barh(names, wapes, color=colors, height=0.58, edgecolor="none")
        for bar, val in zip(bars, wapes, strict=False):
            ax.text(
                val + 0.08,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%",
                va="center",
                color=TEXT_PRIMARY,
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xlabel("Holdout WAPE (%) — Lower is Better", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{evals[rid]['short_name']} — Model Ladder",
            fontsize=11.5,
            fontweight="bold",
            loc="left",
        )
        ax.set_xlim(0, max(wapes) * 1.22)
        ax.grid(True, axis="x")

    fig.suptitle(
        "Out-of-Sample Model Comparison Across Balancing Authorities (45-Day Holdout)",
        fontsize=13,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_calibration_reliability(evals: dict[str, dict[str, Any]], out_path: Path) -> Path:
    rids = list(evals.keys())
    fig, axes = plt.subplots(1, len(rids), figsize=(6.2 * len(rids), 5.0))
    if len(rids) == 1:
        axes = [axes]

    for ax, rid in zip(axes, rids, strict=False):
        raw_pts = evals[rid]["reliability_raw"]
        cqr_pts = evals[rid]["reliability_cqr"]
        nom = [p["nominal_quantile"] * 100.0 for p in raw_pts]
        emp_raw = [p["empirical_quantile"] * 100.0 for p in raw_pts]
        emp_cqr = [p["empirical_quantile"] * 100.0 for p in cqr_pts]

        ax.plot(
            [0, 100],
            [0, 100],
            linestyle="--",
            color=TEXT_MUTED,
            linewidth=1.3,
            label="Perfect Calibration",
        )
        ax.plot(
            nom,
            emp_raw,
            marker="o",
            color=ROSE,
            linewidth=2.0,
            markersize=7,
            label="LightGBM Quantile (Raw)",
        )
        ax.plot(
            nom,
            emp_cqr,
            marker="s",
            color=TEAL,
            linewidth=2.3,
            markersize=7,
            label="LightGBM + Split CQR",
        )

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Nominal Quantile (%)", fontsize=10, fontweight="bold")
        ax.set_ylabel("Empirical CDF Coverage (%)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{evals[rid]['short_name']} — Quantile Reliability",
            fontsize=11.5,
            fontweight="bold",
            loc="left",
        )
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        "Probabilistic Calibration: Raw Quantile GBDT vs. Conformalized Quantile Regression (CQR)",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_horizon_profiles(evals: dict[str, dict[str, Any]], out_path: Path) -> Path:
    rids = list(evals.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    palette = [CYAN, AMBER, TEAL, VIOLET]
    for idx, rid in enumerate(rids):
        hp = evals[rid]["horizon_profile"]
        hs = [p["horizon"] for p in hp]
        wapes = [p["wape_pct"] for p in hp]
        covs = [p["coverage_90_pct"] for p in hp]
        color = palette[idx % len(palette)]
        axes[0].plot(
            hs,
            wapes,
            marker="o",
            linewidth=2.2,
            markersize=4.5,
            color=color,
            label=evals[rid]["short_name"],
        )
        axes[1].plot(
            hs,
            covs,
            marker="s",
            linewidth=2.2,
            markersize=4.5,
            color=color,
            label=evals[rid]["short_name"],
        )

    axes[0].set_title(
        "Forecast Error (WAPE %) by Horizon", fontsize=11.5, fontweight="bold", loc="left"
    )
    axes[0].set_xlabel("Forecast Horizon (Hours Ahead)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("WAPE (%)", fontsize=10, fontweight="bold")
    axes[0].set_xticks([1, 6, 12, 18, 24])
    axes[0].grid(True)
    axes[0].legend(fontsize=9.5)

    axes[1].axhline(90.0, linestyle="--", color=TEAL, linewidth=1.4, label="90% Target Coverage")
    axes[1].set_title(
        "Empirical 90% Interval Coverage by Horizon", fontsize=11.5, fontweight="bold", loc="left"
    )
    axes[1].set_xlabel("Forecast Horizon (Hours Ahead)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("90% Empirical Coverage (%)", fontsize=10, fontweight="bold")
    axes[1].set_xticks([1, 6, 12, 18, 24])
    axes[1].set_ylim(75, 100)
    axes[1].grid(True)
    axes[1].legend(fontsize=9.5)

    fig.suptitle(
        "Horizon Diagnostics Across 1–24 Hour Forecast Window",
        fontsize=13,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_shap_drivers(evals: dict[str, dict[str, Any]], out_path: Path) -> Path:
    rids = list(evals.keys())
    fig, axes = plt.subplots(1, len(rids), figsize=(6.8 * len(rids), 5.0))
    if len(rids) == 1:
        axes = [axes]

    colors = [CYAN, AMBER]
    for idx, (ax, rid) in enumerate(zip(axes, rids, strict=False)):
        items = evals[rid]["shap_importance"][:10][::-1]
        labels = [it["label"] for it in items]
        vals = [it["mean_abs_shap_mw"] for it in items]
        bars = ax.barh(labels, vals, color=colors[idx % len(colors)], height=0.62)
        for bar, val in zip(bars, vals, strict=False):
            ax.text(
                val + max(vals) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,.0f} MW",
                va="center",
                color=TEXT_PRIMARY,
                fontsize=8.5,
            )
        ax.set_xlim(0, max(vals) * 1.24)
        ax.set_xlabel("Mean |SHAP| Impact (MW)", fontsize=10, fontweight="bold")
        ax.set_title(
            f"{evals[rid]['short_name']} — Top Demand Drivers",
            fontsize=11.5,
            fontweight="bold",
            loc="left",
        )
        ax.grid(True, axis="x")

    fig.suptitle(
        "Global TreeSHAP Attribution — Regional Demand Drivers",
        fontsize=13,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path
