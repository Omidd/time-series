# Learning time series with Timestral

Prefer clicking to typing? Run `ts-forecast-app` and follow the same lessons in the browser:
the sidebar holds every option below, and the tabs match lessons 1 to 6.

Each lesson is one command and one idea. Run them in order and look at the charts in `outputs/`.

## 1. Look before you forecast

```bash
ts-forecast explore --dataset weekly_carloads
```

A time series is a value measured at regular steps: carloads per week, cars per day. Open
`outputs/weekly_carloads_explore.png` and find the four building blocks:

- **Level**: the typical value. Chemicals sit around 33,000 carloads a week.
- **Trend**: slow drift up or down. Coal falls about 6% a year; intermodal grows about 3%.
- **Seasonality**: a pattern that repeats on a fixed calendar. Grain peaks every harvest
  (September to November); intermodal has a peak season before the holidays and drops in the
  Christmas week. Weekly data has a season of **52** steps; daily data with a weekday pattern has **7**.
- **Noise**: what is left, which no method can predict.

Every forecasting method is a bet about which of these blocks matter.

## 2. Baselines: the forecasts you must beat

```bash
ts-forecast compare --dataset weekly_carloads --no-timestral
```

`compare` hides the last 13 weeks (the **horizon**), gives each method the rest (the
**context** or history), and scores the forecasts against what really happened. This is a
**backtest**, and it is the only fair test, because no method sees the answers.

The four baselines, each a different bet:

| method | the bet | good when |
|---|---|---|
| `naive` | next week = this week | random-walk series |
| `seasonal_naive(52)` | next week = same week last year | strong, stable seasonality |
| `moving_average(52)` | next week = average of the last year | flat, noisy series |
| `drift` | the line from first to last point continues | steady trend |

For grain, seasonal naive wins by far, because the harvest peak repeats every year. A method
that cannot beat seasonal naive is not worth its complexity.

**Reading the scores**

- **MAE**: average size of the miss, in carloads.
- **RMSE**: like MAE but punishes big misses more.
- **MASE**: MAE divided by the typical error of "same as one season ago" on the history. Below 1
  is good. It has no units, so you can compare it across commodities.

## 3. Add Timestral

```bash
ts-forecast compare --dataset weekly_carloads
```

Timestral is a **foundation model**: a transformer pretrained on a huge number of time series,
used here **zero-shot**, meaning it is not trained on your data at all. It reads the context and
outputs the forecast, the way a language model continues text. Things to notice:

- It reads up to 32,768 past steps and splits them into patches (small chunks of steps).
- It gives **21 quantiles** per step, not one number. The 0.5 quantile is the median (the line
  in the chart); the band from 0.1 to 0.9 is where it expects the real value 80% of the time.
- Two extra scores for that: **WQL** (weighted quantile loss: how good the whole range is, lower
  is better) and **coverage_80** (share of actual values inside the 80% band; should be near 0.80.
  Much lower means overconfident, much higher means too cautious).

What we got on grain with `Timestral-5M`: MASE **0.49** against **1.24** for seasonal naive, so
it found the harvest peak and also its level this year. Its coverage_80 was 1.0: every actual
value fell inside the band, which means the band was wider than it needed to be.

Try other commodities: `--target coal`, `--target intermodal`, `--target chemicals`. In our runs
Timestral beat seasonal naive on all four (coal 0.41 vs 1.29, intermodal 0.58 vs 0.79, chemicals
0.68 vs 1.04). Coal is a good one to look at: seasonal naive copies last year's level and misses
the decline, while Timestral follows the trend.

## 4. Covariates: using what you already know about the future

```bash
ts-forecast compare --dataset daily_yard --known ''                              # arrivals alone
ts-forecast compare --dataset daily_yard                                         # with the train plan
```

A yard knows things ahead of time: the **operating plan** (`scheduled_trains`) and **planned
track maintenance** (`maintenance`, 0 or 1). These are **known-future covariates**: extra series
whose future values you have. Timestral reads them but never forecasts them. Compare the two
runs. In ours, without the plan Timestral scored MASE 0.87 and lost to seasonal naive (0.71);
with the plan it dropped to **0.40**, cutting its average miss from 134 to 62 cars a day. The
plan tells it exactly which days are light and when track work is coming, which no pattern in
the history can.

The other kind, **past covariates** (`--past col`), are only known up to today, for example
yesterday's dwell time. They help explain the history but not the future directly.

## 5. Several series at once

```bash
ts-forecast compare --dataset weekly_carloads --target grain,coal,intermodal
```

With several targets, Timestral forecasts them **jointly** as variates of one series, so it can
use one to inform another. Each gets its own chart and score row.

## 6. Forecast the real future

```bash
ts-forecast future --dataset weekly_carloads --target intermodal --horizon 8
```

No holdout now: this forecasts 8 weeks past the last data point. Look at the first week
(2025-12-29): the data has a sharp Christmas-week drop every year, but Timestral's median does
not dip there. With only five examples of a one-week event, the model treats it as noise. This is
where a known covariate (a 0/1 holiday flag) would help. With known covariates, put
the future rows in your CSV with the covariates filled and the target empty.

## 7. Try your own changes

- Shorten the history: does Timestral still find the harvest peak with only 60 weeks? (Edit the
  CSV, or slice the frame in `examples/quickstart.py`.)
- Make it harder: raise the noise or add a sudden shift in `data.py`, regenerate with
  `python -m ts_forecast.data`, and rerun.
- Bigger model: `--model mistralai/Timestral-28M` (111 MB). Is it worth it here?
- Add a method of your own in `methods.py` (for example exponential smoothing) and see where it ranks.
