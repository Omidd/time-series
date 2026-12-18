"""Point and probabilistic forecast metrics."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mase(y: np.ndarray, yhat: np.ndarray, history: np.ndarray, season: int) -> float:
    """MAE scaled by the in-sample MAE of the seasonal naive forecast."""
    scale = np.mean(np.abs(history[season:] - history[:-season]))
    return float(mae(y, yhat) / scale) if scale > 0 else float("nan")


def weighted_quantile_loss(y: np.ndarray, quantiles: np.ndarray, levels: tuple[float, ...]) -> float:
    """Mean pinball loss over the quantile levels, divided by sum(|y|) (GluonTS-style WQL)."""
    q = np.asarray(levels)
    diff = y[:, None] - quantiles  # (H, Q)
    loss = np.maximum(q * diff, (q - 1) * diff)
    return float(2 * loss.sum(axis=0).mean() / np.abs(y).sum())


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of actual values inside [lower, upper]."""
    return float(np.mean((y >= lower) & (y <= upper)))


def evaluate(
    y: np.ndarray,
    median: np.ndarray,
    history: np.ndarray,
    season: int,
    quantiles: np.ndarray | None = None,
    levels: tuple[float, ...] | None = None,
) -> dict[str, float]:
    out = {"MAE": mae(y, median), "RMSE": rmse(y, median), "MASE": mase(y, median, history, season)}
    if quantiles is not None and levels is not None:
        out["WQL"] = weighted_quantile_loss(y, quantiles, levels)
        out["coverage_80"] = coverage(y, quantiles[:, levels.index(0.1)], quantiles[:, levels.index(0.9)])
    return out
