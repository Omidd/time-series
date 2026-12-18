"""Backtest, compare and forecast with any method from `ts_forecast.methods`.

A frame holds a timestamp column, one or more target columns and optional covariate columns.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ts_forecast.methods import Prediction
from ts_forecast.metrics import evaluate


@dataclass
class ForecastResult:
    method: str
    timestamps: pd.DatetimeIndex
    targets: list[str]
    prediction: Prediction
    actuals: np.ndarray | None = None  # (V, H), set by backtest
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)  # per target

    def to_frame(self) -> pd.DataFrame:
        """Long table: one row per timestamp and target."""
        p = self.prediction
        parts = []
        for v, name in enumerate(self.targets):
            part = pd.DataFrame({"timestamp": self.timestamps, "method": self.method, "target": name,
                                 "forecast": p.point[v]})
            if p.quantiles is not None:
                part["p10"], part["p90"] = p.quantile(0.1)[v], p.quantile(0.9)[v]
            if self.actuals is not None:
                part["actual"] = self.actuals[v]
            parts.append(part)
        return pd.concat(parts, ignore_index=True)


def _matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray | None:
    return df[list(cols)].to_numpy(dtype=float).T if cols else None  # (C, T)


def backtest(
    df: pd.DataFrame,
    method,
    targets: Sequence[str],
    horizon: int,
    season: int,
    past_covariates: Sequence[str] = (),
    known_covariates: Sequence[str] = (),
    time_col: str = "timestamp",
) -> ForecastResult:
    """Hide the last `horizon` rows, forecast them from the rest, and score the forecast.

    This is the honest way to test a forecast: the method never sees the values it is graded on.
    """
    df = df.dropna(subset=list(targets)).reset_index(drop=True)
    if len(df) <= horizon + season:
        raise ValueError(f"need more than horizon + season = {horizon + season} rows, got {len(df)}")
    history, test = df.iloc[:-horizon], df.iloc[-horizon:]
    hist = _matrix(history, targets)
    pred = method.forecast(hist, horizon, _matrix(history, past_covariates), _matrix(df, known_covariates))
    actuals = _matrix(test, targets)
    result = ForecastResult(method.name, pd.DatetimeIndex(test[time_col]), list(targets), pred, actuals)
    for v, name in enumerate(targets):
        q = pred.quantiles[v] if pred.quantiles is not None else None
        result.metrics[name] = evaluate(actuals[v], pred.point[v], hist[v], season, q, pred.quantile_levels)
    return result


def compare(df: pd.DataFrame, methods: Sequence, targets: Sequence[str], horizon: int, season: int,
            **kwargs) -> tuple[list[ForecastResult], pd.DataFrame]:
    """Backtest every method on the same holdout. Returns the results and a metrics table."""
    results = [backtest(df, m, targets, horizon, season, **kwargs) for m in methods]
    rows = [{"method": r.method, "target": t, **r.metrics[t]} for r in results for t in r.targets]
    table = pd.DataFrame(rows).sort_values(["target", "MASE"]).reset_index(drop=True)
    return results, table


def forecast_future(
    df: pd.DataFrame,
    method,
    targets: Sequence[str],
    horizon: int,
    past_covariates: Sequence[str] = (),
    known_covariates: Sequence[str] = (),
    time_col: str = "timestamp",
) -> ForecastResult:
    """Forecast `horizon` steps past the last observed target value.

    With known covariates the frame must already hold the future rows: timestamps and covariate
    values filled in, target cells empty.
    """
    observed = df[list(targets)].notna().all(axis=1).to_numpy()
    last = int(np.flatnonzero(observed)[-1])
    history, future = df.iloc[: last + 1], df.iloc[last + 1 : last + 1 + horizon]
    known = None
    if known_covariates:
        if len(future) < horizon:
            raise ValueError(f"known covariates need {horizon} future rows after the last target value, "
                             f"found {len(future)}")
        if future[list(known_covariates)].isna().any().any():
            raise ValueError("known covariates have missing values in the future rows")
        known = _matrix(pd.concat([history, future]), known_covariates)
        timestamps = pd.DatetimeIndex(future[time_col])
    else:
        with warnings.catch_warnings():  # pandas 3 warns that infer_freq will return an offset
            warnings.simplefilter("ignore")
            freq = pd.infer_freq(history[time_col].iloc[-50:])
        if freq is None:
            raise ValueError("cannot infer the time step from the timestamps; add the future rows to the CSV")
        timestamps = pd.date_range(history[time_col].iloc[-1], periods=horizon + 1, freq=freq)[1:]
    pred = method.forecast(_matrix(history, targets), horizon, _matrix(history, past_covariates), known)
    return ForecastResult(method.name, timestamps, list(targets), pred)
