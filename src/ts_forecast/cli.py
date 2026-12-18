"""Command line: `ts-forecast explore|compare|future` (or `python -m ts_forecast ...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ts_forecast.data import load_csv, load_dataset
from ts_forecast.methods import Timestral, baselines, regressions
from ts_forecast.pipeline import compare, forecast_future
from ts_forecast.plot import plot_comparison, plot_series

# Sensible settings for each sample dataset; any flag overrides them.
DEFAULTS = {
    "weekly_carloads": dict(target="grain", season=52, horizon=13, known="", history=156),
    "daily_yard": dict(target="cars_arrived", season=7, horizon=14, known="scheduled_trains,maintenance",
                       history=90),
}
FALLBACK = dict(target=None, season=7, horizon=14, known="", history=200)


def _split(value: str | None) -> list[str]:
    return [c.strip() for c in value.split(",") if c.strip()] if value else []


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="ts-forecast", description="Learn forecasting with Timestral.")
    p.add_argument("command", choices=["explore", "compare", "future"])
    p.add_argument("--dataset", default="weekly_carloads", help="sample dataset name or path to a CSV")
    p.add_argument("--time-col", default="timestamp")
    p.add_argument("--target", help="target column(s), comma separated")
    p.add_argument("--known", help="known-future covariate columns, comma separated ('' for none)")
    p.add_argument("--past", default="", help="past-only covariate columns, comma separated")
    p.add_argument("--horizon", type=int, help="steps to forecast")
    p.add_argument("--season", type=int, help="season length in steps (7 for daily, 52 for weekly)")
    p.add_argument("--model", default="mistralai/Timestral-5M", help="Timestral Hub repo id or local directory")
    p.add_argument("--no-timestral", action="store_true", help="run only the simple baselines")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="outputs")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    is_csv = a.dataset.endswith(".csv")
    df = load_csv(a.dataset, a.time_col) if is_csv else load_dataset(a.dataset)
    d = FALLBACK if is_csv else DEFAULTS.get(a.dataset, FALLBACK)
    name = Path(a.dataset).stem
    out = Path(a.out)
    columns = [c for c in df.columns if c != a.time_col]

    if a.command == "explore":
        print(df.describe().round(1).T.to_string())
        print(f"\nWrote {plot_series(df, columns, out / f'{name}_explore.png', a.time_col)}")
        return

    targets = _split(a.target or d["target"] or columns[0])
    known = _split(a.known if a.known is not None else d["known"])
    horizon, season = a.horizon or d["horizon"], a.season or d["season"]
    methods = [] if a.no_timestral else [Timestral.from_pretrained(a.model, a.device)]
    kwargs = dict(past_covariates=_split(a.past), known_covariates=known, time_col=a.time_col)

    if a.command == "compare":
        methods += baselines(season) + regressions(season)
        results, table = compare(df, methods, targets, horizon, season, **kwargs)
        out.mkdir(parents=True, exist_ok=True)
        pd.concat([r.to_frame() for r in results]).to_csv(out / f"{name}_compare.csv", index=False)
        for t in targets:
            plot_comparison(df, results, t, out / f"{name}_{t}_compare.png", d["history"], a.time_col)
        print(f"Backtest: last {horizon} steps hidden, season = {season}. Sorted best first by MASE.")
        print("MASE < 1 means better than the seasonal naive forecast's typical in-sample error.\n")
        print(table.round(3).to_string(index=False))
        print(f"\nCharts and forecasts written to {out}/")
    else:
        if not methods:
            raise SystemExit("future needs Timestral; drop --no-timestral")
        result = forecast_future(df, methods[0], targets, horizon, **kwargs)
        out.mkdir(parents=True, exist_ok=True)
        result.to_frame().to_csv(out / f"{name}_future.csv", index=False)
        print(result.to_frame().round(0).to_string(index=False))
        print(f"\nWrote {out / f'{name}_future.csv'}")


def app() -> None:
    """Start the Forecasting Lab in the browser (`ts-forecast-app`)."""
    import sys

    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py")), "--browser.gatherUsageStats", "false",
                "--client.toolbarMode", "minimal", "--theme.primaryColor", "#257de0"]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
