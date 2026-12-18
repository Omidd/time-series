"""Static charts: explore a dataset, and compare forecasts against what really happened."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ts_forecast.pipeline import ForecastResult  # noqa: E402

# Categorical colours in a fixed order. Known methods always get the same colour, whatever else is plotted.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLORS = {"timestral": 0, "seasonal_naive": 1, "naive": 2, "moving_average": 3, "drift": 4,
                 "linear_trend": 5, "trend_plus_season": 6}
INK, MUTED = "#191919", "#8a8a8a"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#666666", labelsize=8)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_series(df: pd.DataFrame, columns: Sequence[str], path: str | Path, time_col: str = "timestamp") -> Path:
    """One small panel per column, sharing the time axis. Each panel has its own scale."""
    fig, axes = plt.subplots(len(columns), 1, figsize=(11, 2.2 * len(columns)), sharex=True, squeeze=False)
    for ax, col in zip(axes[:, 0], columns):
        ax.plot(df[time_col], df[col], color=PALETTE[0], lw=1)
        _style(ax, col)
    return _save(fig, path)


def plot_comparison(
    df: pd.DataFrame,
    results: Sequence[ForecastResult],
    target: str,
    path: str | Path,
    history_steps: int = 104,
    time_col: str = "timestamp",
) -> Path:
    """Recent history, the actual holdout values and each method's forecast for one target.

    Timestral also gets its 80% band (10th to 90th percentile).
    """
    fig, ax = plt.subplots(figsize=(11, 4.2))
    start = results[0].timestamps[0]
    hist = df[df[time_col] < start].tail(history_steps)
    ax.plot(hist[time_col], hist[target], color=MUTED, lw=1, label="history")
    for i, r in enumerate(results):
        v = r.targets.index(target)
        slot = METHOD_COLORS.get(r.method.split("(")[0], len(METHOD_COLORS) + i)
        color = PALETTE[slot % len(PALETTE)]
        p = r.prediction
        if p.quantiles is not None and r.method.startswith("timestral"):  # one band keeps the chart readable
            ax.fill_between(r.timestamps, p.quantile(0.1)[v], p.quantile(0.9)[v], color=color, alpha=0.18, lw=0,
                            label=f"{r.method} 80% band")
        ax.plot(r.timestamps, p.point[v], color=color, lw=2 if r.method.startswith("timestral") else 1.2, label=r.method,
                zorder=3 if r.method.startswith("timestral") else 2)
    if results[0].actuals is not None:
        v = results[0].targets.index(target)
        ax.plot(results[0].timestamps, results[0].actuals[v], color=INK, lw=1.4, label="actual")
    ax.axvline(start, color=MUTED, lw=0.8, ls=":")
    _style(ax, f"{target}: forecasts from {start:%Y-%m-%d}")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=8, frameon=False, fontsize=8)
    return _save(fig, path)
