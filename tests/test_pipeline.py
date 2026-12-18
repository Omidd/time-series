"""Offline tests: a tiny randomly initialised Timestral model stands in for the pretrained weights."""

import numpy as np
import pandas as pd
import pytest
import torch
from timestral import TimestralConfig, TimestralForecaster, TimestralModel

from ts_forecast import (Drift, MovingAverage, Naive, SeasonalNaive, Timestral, backtest, baselines, compare,
                         daily_yard, forecast_future, weekly_carloads)
from ts_forecast.metrics import coverage, mase, weighted_quantile_loss
from ts_forecast.plot import plot_comparison, plot_series

KNOTS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


@pytest.fixture(scope="module")
def timestral() -> Timestral:
    config = TimestralConfig(
        patch_size=8, d_model=32, num_heads=4, mlp_hidden_dim=64,
        block_schedule=("time", "time_variate"), quantile_knots=KNOTS, block_size=4, context_length=512,
    )
    torch.manual_seed(0)
    model = TimestralModel(config)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return Timestral(TimestralForecaster(model.eval()))


@pytest.fixture(scope="module")
def yard() -> pd.DataFrame:
    return daily_yard(days=200)


def test_datasets():
    w = weekly_carloads()
    assert list(w.columns) == ["timestamp", "grain", "coal", "intermodal", "chemicals"]
    assert len(w) == 260 and (w.iloc[:, 1:] > 0).all().all()
    y = daily_yard()
    assert set(y["maintenance"].unique()) == {0, 1}


def test_baselines():
    h = np.arange(10, dtype=float)[None]
    assert Naive().forecast(h, 3).point.tolist() == [[9, 9, 9]]
    assert SeasonalNaive(3).forecast(h, 5).point.tolist() == [[7, 8, 9, 7, 8]]
    assert MovingAverage(2).forecast(h, 2).point.tolist() == [[8.5, 8.5]]
    assert Drift().forecast(h, 2).point.tolist() == [[10, 11]]


def test_metrics():
    y = np.array([1.0, 2.0, 3.0])
    assert mase(y, y, np.arange(10.0), 1) == 0
    assert coverage(y, y - 1, y + 1) == 1
    assert weighted_quantile_loss(y, np.repeat(y[:, None], 3, 1), (0.1, 0.5, 0.9)) == 0


@pytest.mark.parametrize("known", [(), ("scheduled_trains", "maintenance")])
def test_timestral_backtest(timestral, yard, known):
    r = backtest(yard, timestral, ["cars_arrived"], horizon=14, season=7, known_covariates=known)
    assert r.prediction.quantiles.shape == (1, 14, len(KNOTS))
    assert np.isfinite(r.prediction.quantiles).all()
    assert {"MAE", "MASE", "WQL", "coverage_80"} <= set(r.metrics["cars_arrived"])


def test_compare(timestral, yard, tmp_path):
    results, table = compare(yard, [timestral, *baselines(7)], ["cars_arrived"], horizon=14, season=7)
    assert len(results) == 5 and len(table) == 5
    assert table["MASE"].is_monotonic_increasing
    assert plot_comparison(yard, results, "cars_arrived", tmp_path / "c.png").stat().st_size > 0
    assert plot_series(yard, ["cars_arrived"], tmp_path / "s.png").stat().st_size > 0


def test_multivariate(timestral):
    r = backtest(weekly_carloads(), timestral, ["grain", "coal"], horizon=13, season=52)
    assert r.prediction.point.shape == (2, 13) and set(r.metrics) == {"grain", "coal"}


def test_forecast_future(timestral, yard):
    r = forecast_future(yard, timestral, ["cars_arrived"], horizon=7)
    assert r.timestamps[0] == yard["timestamp"].iloc[-1] + pd.Timedelta(days=1)
    df = yard.copy()
    df.loc[df.index[-7:], "cars_arrived"] = np.nan  # future rows: plan known, arrivals unknown
    r = forecast_future(df, timestral, ["cars_arrived"], 7, known_covariates=["scheduled_trains", "maintenance"])
    assert (r.timestamps == pd.DatetimeIndex(df["timestamp"].iloc[-7:])).all()
    with pytest.raises(ValueError, match="future rows"):
        forecast_future(df, timestral, ["cars_arrived"], 14, known_covariates=["scheduled_trains"])


def test_simple_linear_regression_matches_course_workbook():
    # The worked example in "Simple Linear Regression: Under the Hood": Cells (y) against Temp (x).
    from ts_forecast import simple_linear_regression

    x = np.array([40, 40, 60, 60, 80, 80, 100, 100], dtype=float)
    y = np.array([1.2, 1, 1.45, 1.55, 2.15, 2.25, 3.1, 3.28])
    f = simple_linear_regression(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    assert f["Slope"] == pytest.approx(slope) and f["Intercept"] == pytest.approx(intercept)
    assert f["SSR"] + f["SSE"] == pytest.approx(f["SSTo"])
    assert f["R2"] == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    assert f["MSE"] == pytest.approx(f["SSE"] / 6)


def test_regression_methods_recover_known_patterns():
    from ts_forecast import LinearTrend, SeasonalRegression

    t = np.arange(70, dtype=float)
    line = (5 + 2 * t)[None]
    p = LinearTrend().forecast(line, 3)
    assert p.point[0] == pytest.approx([145, 147, 149])
    weekly = (100 + 0.5 * t + np.tile([0, 10, 20, 30, 40, -20, -30], 10))[None]
    m = SeasonalRegression(7)
    p = m.forecast(weekly, 7)
    expected = 100 + 0.5 * np.arange(70, 77) + np.array([0, 10, 20, 30, 40, -20, -30])
    assert p.point[0] == pytest.approx(expected) and m.fit[0]["R2"] == pytest.approx(1)
    assert (np.diff(p.quantiles, axis=-1) >= 0).all()


def test_regressions_in_compare(yard):
    from ts_forecast import regressions

    results, table = compare(yard, regressions(7), ["cars_arrived"], horizon=14, season=7)
    assert {"linear_trend", "trend_plus_season(7)"} == set(table["method"])
    assert table.set_index("method").loc["trend_plus_season(7)", "coverage_80"] > 0
