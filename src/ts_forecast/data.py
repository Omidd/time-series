"""Sample datasets shaped like Class I railroad supply chain data, plus a CSV loader.

The data are synthetic, so every pattern in them is known and documented below. That makes
them good for learning: you can check whether a method picked up a pattern you know is there.

- `weekly_carloads`: weekly carloads by commodity, the kind of traffic railroads report every week.
- `daily_yard`: daily cars arriving at a classification yard, with known-in-advance drivers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _bump(day_of_year: np.ndarray, center: float, width: float) -> np.ndarray:
    """A smooth yearly peak around `center` (day of year), wrapping across new year."""
    d = np.abs(day_of_year - center)
    d = np.minimum(d, 365 - d)
    return np.exp(-(d**2) / (2 * width**2))


def weekly_carloads(years: int = 5, start: str = "2021-01-04", seed: int = 1) -> pd.DataFrame:
    """Weekly carloads for four commodities. One row per week (weeks end on Monday).

    Patterns built in, so you know what a good forecast should find:

    - `grain`: flat level, strong harvest peak from September to November (yearly season).
    - `coal`: steady decline (trend) with a winter heating bump.
    - `intermodal` (containers and trailers): growth, a peak season from August to October,
      and a sharp drop in the week between Christmas and New Year.
    - `chemicals`: stable and smooth, small noise. The easiest one to forecast.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=years * 52, freq="W-MON")
    doy = ts.day_of_year.to_numpy().astype(float)
    t = np.arange(len(ts)) / 52  # years since start

    grain = 21000 + 9000 * _bump(doy, 290, 28) + rng.normal(0, 900, len(ts))
    coal = 62000 * (1 - 0.06 * t) + 6000 * _bump(doy, 15, 35) + rng.normal(0, 1800, len(ts))
    holiday = np.where((ts.month == 12) & (ts.day >= 24) | (ts.month == 1) & (ts.day <= 2), 0.7, 1.0)
    intermodal = (250000 * (1 + 0.03 * t) + 30000 * _bump(doy, 245, 30)) * holiday + rng.normal(0, 5000, len(ts))
    chemicals = 33000 + 400 * t + rng.normal(0, 500, len(ts))

    df = pd.DataFrame({"timestamp": ts, "grain": grain, "coal": coal, "intermodal": intermodal,
                       "chemicals": chemicals})
    for c in df.columns[1:]:
        df[c] = df[c].round().astype(int)
    return df


def daily_yard(days: int = 365 * 2, start: str = "2025-01-01", seed: int = 2) -> pd.DataFrame:
    """Daily cars arriving at a classification yard.

    Columns:
    - `cars_arrived` (target): weekday pattern (low on weekends), trend, noise.
    - `scheduled_trains` (known covariate): trains in the operating plan, published ahead of time.
      Each train brings roughly 70 cars.
    - `maintenance` (known covariate, 0/1): planned track work that cuts arrivals by about 25%.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days, freq="D")
    dow = ts.day_of_week.to_numpy()
    base_trains = np.array([24, 26, 26, 25, 24, 17, 15])[dow]
    scheduled = base_trains + rng.integers(-2, 3, days) + (np.arange(days) // 120)
    maintenance = np.zeros(days, dtype=int)
    for s in rng.choice(np.arange(7, days - 7), size=days // 45, replace=False):
        maintenance[s : s + rng.integers(1, 4)] = 1  # windows of one to three days
    cars = scheduled * 70 * np.where(maintenance == 1, 0.75, 1.0) + rng.normal(0, 60, days)
    return pd.DataFrame({"timestamp": ts, "cars_arrived": cars.round().astype(int),
                         "scheduled_trains": scheduled, "maintenance": maintenance})


DATASETS = {"weekly_carloads": weekly_carloads, "daily_yard": daily_yard}


def load_dataset(name: str) -> pd.DataFrame:
    """Load a sample dataset by name: from `data/<name>.csv` if present, else generate it."""
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        return load_csv(path)
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)} or pass a CSV path")
    return DATASETS[name]()


def load_csv(path: str | Path, time_col: str = "timestamp") -> pd.DataFrame:
    """Read a CSV with a timestamp column, sorted by time."""
    df = pd.read_csv(path, parse_dates=[time_col])
    return df.sort_values(time_col).reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for name, make in DATASETS.items():
        make().to_csv(DATA_DIR / f"{name}.csv", index=False)
        print(f"wrote {DATA_DIR / name}.csv")
