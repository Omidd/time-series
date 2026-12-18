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
from statistics import NormalDist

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


# Quantile levels the regression methods report, from their normal prediction interval.
REGRESSION_LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def _interval(yhat: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Quantiles of a normal distribution around each Yhat: `(H,)` -> `(H, Q)`."""
    z = np.array([NormalDist().inv_cdf(q) for q in REGRESSION_LEVELS])
    return yhat[:, None] + se[:, None] * z


def simple_linear_regression(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit y = Intercept + Slope * x by least squares, step by step as in the course workbook."""
    n = len(y)
    xbar, ybar = x.mean(), y.mean()
    sxx = ((x - xbar) ** 2).sum()
    slope = ((y - ybar) * (x - xbar)).sum() / sxx
    intercept = ybar - slope * xbar
    yhat = intercept + slope * x
    ssr, sse, ssto = ((yhat - ybar) ** 2).sum(), ((y - yhat) ** 2).sum(), ((y - ybar) ** 2).sum()
    out = dict(n=n, Xbar=xbar, Ybar=ybar, Sxx=sxx, Slope=slope, Intercept=intercept, SSR=ssr, SSE=sse, SSTo=ssto,
               MSE=sse / (n - 2), R2=ssr / ssto if ssto > 0 else float("nan"))
    return {k: float(v) for k, v in out.items()}


class LinearTrend:
    """Simple linear regression of the series (y) on time (x = 0, 1, 2, ...), extended into the future.

    Same steps and names as the course workbook *Simple Linear Regression: Under the Hood*:

        Slope     = sum((Yi - Ybar) * (Xi - Xbar)) / sum((Xi - Xbar)^2)
        Intercept = Ybar - Slope * Xbar
        Yhat      = Intercept + Slope * x
        SSE = sum((Yi - Yhat)^2), SSR = sum((Yhat - Ybar)^2), SSTo = sum((Yi - Ybar)^2)
        MSE = SSE / (n - 2), R^2 = SSR / SSTo

    The forecast range is a normal prediction interval:
    Yhat +- z * sqrt(MSE * (1 + 1/n + (x0 - Xbar)^2 / sum((Xi - Xbar)^2))).
    After `forecast`, `fit` holds these numbers and `fitted` the Yhat line over the history, per target.
    """

    name = "linear_trend"

    def __init__(self) -> None:
        self.fit: list[dict[str, float]] = []
        self.fitted: list[np.ndarray] = []

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        n = history.shape[1]
        x = np.arange(n, dtype=float)
        x0 = np.arange(n, n + horizon, dtype=float)
        points, quantiles, self.fit, self.fitted = [], [], [], []
        for y in history.astype(float):
            f = simple_linear_regression(x, y)
            self.fitted.append(f["Intercept"] + f["Slope"] * x)
            point = f["Intercept"] + f["Slope"] * x0
            se = np.sqrt(f["MSE"] * (1 + 1 / n + (x0 - f["Xbar"]) ** 2 / f["Sxx"]))
            points.append(point)
            quantiles.append(_interval(point, se))
            self.fit.append(f)
        return Prediction(np.array(points), np.array(quantiles), REGRESSION_LEVELS)


class SeasonalRegression:
    """Multiple linear regression: a time trend plus one 0/1 term for each position in the season.

    With `season=52` on weekly data the season terms are week-of-year effects; with `season=7` on
    daily data they are day-of-week effects. Each term answers "how much above or below the trend is
    this week (or day) on average?". Fitted by least squares, the same idea as the simple regression,
    with more x columns. The forecast range is a normal interval using MSE = SSE / (n - k), where k
    is the number of fitted coefficients.
    """

    def __init__(self, season: int) -> None:
        self.season = season
        self.name = f"trend_plus_season({season})"
        self.fit: list[dict[str, float]] = []
        self.fitted: list[np.ndarray] = []

    def _design(self, t: np.ndarray) -> np.ndarray:
        dummies = np.eye(self.season)[t % self.season]  # one column per season position
        return np.column_stack([t.astype(float), dummies])  # the dummies together act as the intercept

    def forecast(self, history, horizon, past_covariates=None, known_covariates=None) -> Prediction:
        n = history.shape[1]
        X = self._design(np.arange(n))
        X0 = self._design(np.arange(n, n + horizon))
        k = X.shape[1]
        points, quantiles, self.fit, self.fitted = [], [], [], []
        for y in history.astype(float):
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            yhat, ybar = X @ beta, y.mean()
            self.fitted.append(yhat)
            sse, ssto = ((y - yhat) ** 2).sum(), ((y - ybar) ** 2).sum()
            mse = sse / max(n - k, 1)
            point = X0 @ beta
            points.append(point)
            quantiles.append(_interval(point, np.full(horizon, np.sqrt(mse))))
            fit = dict(n=n, k=k, Slope=beta[0], SSR=ssto - sse, SSE=sse, SSTo=ssto, MSE=mse,
                       R2=1 - sse / ssto if ssto > 0 else float("nan"))
            self.fit.append({key: float(v) for key, v in fit.items()})
        return Prediction(np.array(points), np.array(quantiles), REGRESSION_LEVELS)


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


def regressions(season: int) -> list:
    """The regression methods: a straight trend line, and a trend line plus seasonal terms."""
    return [LinearTrend(), SeasonalRegression(season)]
