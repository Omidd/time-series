"""Forecasting methods behind one small interface, so they can be compared side by side.

Every method gets the same inputs:

- `history`: `(V, T)` array, the past values of the V target series;
- `horizon`: how many steps ahead to forecast;
- `past_covariates`: `(C, T)` or None, extra series known only up to now;
- `known_covariates`: `(C, T + horizon)` or None, extra series also known for the future.

and returns a `Prediction` with a point forecast `(V, H)` and, if it can, quantiles `(V, H, Q)`.
To add a method, write a class with a `name` and a `forecast` method, and add it to `METHODS`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Prediction:
    point: np.ndarray  # (V, H)
    quantiles: np.ndarray | None = None  # (V, H, Q)
    quantile_levels: tuple[float, ...] | None = None

    def quantile(self, level: float) -> np.ndarray:
        if self.quantiles is None or self.quantile_levels is None:
            raise ValueError("this method gives no quantiles")
        return self.quantiles[..., self.quantile_levels.index(level)]


class Naive:
    """Tomorrow looks like today: repeat the last value."""

    name = "naive"

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        return Prediction(np.repeat(history[:, -1:], horizon, axis=1).astype(float))


class SeasonalNaive:
    """Repeat the last full season (last week for daily data, last year for weekly data)."""

    def __init__(self, season: int) -> None:
        self.season = season
        self.name = f"seasonal_naive({season})"

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        last = history[:, -self.season :]
        reps = int(np.ceil(horizon / self.season))
        return Prediction(np.tile(last, reps)[:, :horizon].astype(float))


class MovingAverage:
    """Average of the last `window` values, held flat."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.name = f"moving_average({window})"

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        mean = history[:, -self.window :].mean(axis=1, keepdims=True)
        return Prediction(np.repeat(mean, horizon, axis=1))


class Drift:
    """Draw a straight line from the first to the last value and extend it."""

    name = "drift"

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        slope = (history[:, -1] - history[:, 0]) / max(history.shape[1] - 1, 1)
        steps = np.arange(1, horizon + 1)
        return Prediction(history[:, -1:] + slope[:, None] * steps)


class Timestral:
    """Mistral AI's pretrained Timestral model, zero-shot (no training on your data).

    Gives 21 quantiles per step, so it says how uncertain it is, and can use covariates.
    """

    def __init__(self, forecaster, use_covariates: bool = True) -> None:
        self.forecaster = forecaster
        self.use_covariates = use_covariates
        self.name = "timestral" if use_covariates else "timestral(no covariates)"

    @classmethod
    def from_pretrained(cls, model: str = "mistralai/Timestral-5M", device: str = "cpu", **kwargs) -> "Timestral":
        from timestral import TimestralForecaster

        return cls(TimestralForecaster.from_pretrained(model, device=device), **kwargs)

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        use = self.use_covariates
        fc = self.forecaster.forecast(
            history[None].astype(np.float32),  # (1, V, T): one series with V variates
            prediction_length=horizon,
            past_covariates=past_covariates[None].astype(np.float32) if use and past_covariates is not None else None,
            known_covariates=known_covariates[None].astype(np.float32) if use and known_covariates is not None else None,
        )
        q = fc.quantiles[0].cpu().numpy()
        return Prediction(fc.median[0].cpu().numpy(), q, fc.quantile_levels)


def baselines(season: int) -> list:
    """The simple methods every forecast should be compared against."""
    return [Naive(), SeasonalNaive(season), MovingAverage(season), Drift()]
