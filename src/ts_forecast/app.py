"""Forecasting Lab: a browser interface for exploring time series and comparing forecasting methods.

Start it with `ts-forecast-app` (or `streamlit run src/ts_forecast/app.py`). It opens in your browser.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ts_forecast.data import DATASETS, load_dataset
from ts_forecast.methods import (Drift, LinearTrend, MovingAverage, Naive, SeasonalNaive, SeasonalRegression,
                                 Timestral)
from ts_forecast.pipeline import compare, forecast_future
from ts_forecast.plot import INK, METHOD_COLORS, MUTED, PALETTE

st.set_page_config(page_title="Forecasting Lab", layout="wide")

# Settings that suit each sample dataset.
PRESETS = {
    "weekly_carloads": dict(label="Weekly carloads by commodity", target="grain", season=52, horizon=13,
                            known=[], unit="carloads per week", step="week"),
    "daily_yard": dict(label="Daily cars arriving at a yard", target="cars_arrived", season=7, horizon=14,
                       known=["scheduled_trains", "maintenance"], unit="cars per day", step="day"),
}
MODELS = {"Timestral-5M (21 MB, fastest)": "mistralai/Timestral-5M",
          "Timestral-28M (111 MB)": "mistralai/Timestral-28M",
          "Timestral-123M (490 MB)": "mistralai/Timestral-123M",
          "Timestral-209M (837 MB, most accurate)": "mistralai/Timestral-209M"}
METHOD_HELP = {
    "timestral": "Pretrained transformer. Reads the history like a language model reads text and predicts "
                 "a range of outcomes, not just one number. Not trained on your data.",
    "seasonal_naive": "Repeats the last full season: same week last year, or same weekday last week.",
    "naive": "Repeats the last value. Tomorrow looks like today.",
    "moving_average": "Averages the last season of values and holds that flat.",
    "drift": "Draws a straight line from the first to the last value and extends it.",
    "linear_trend": "Simple linear regression on time: the best-fitting straight line through all the history "
                    "(least squares), extended forward. Gives a range from its prediction interval.",
    "trend_plus_season": "Multiple regression: the trend line plus one 0/1 term per position in the season "
                         "(week of year, or day of week), so each week or day gets its own average lift.",
}
METRIC_HELP = {
    "MAE": "Average size of the miss, in the data's own units.",
    "RMSE": "Like MAE, but big misses count extra.",
    "MASE": "MAE divided by the typical error of 'same as one season ago' on the history. Below 1 is good. "
            "No units, so you can compare across series.",
    "WQL": "Weighted quantile loss: how good the whole predicted range is, not just the middle line. Lower is better.",
    "coverage_80": "Share of real values that fell inside the 80% band. Near 0.80 is right; lower means "
                   "overconfident, higher means too cautious.",
}


def color(method: str) -> str:
    return PALETTE[METHOD_COLORS.get(method.split("(")[0], 7) % len(PALETTE)]


def style(fig: go.Figure, height: int = 420, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title,
        plot_bgcolor="white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0),
    )
    fig.update_traces(mode="lines")
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


@st.cache_resource(show_spinner="Loading Timestral (downloads once, then cached)...")
def get_timestral(repo: str):
    return Timestral.from_pretrained(repo).forecaster


@st.cache_data
def get_dataset(name: str) -> pd.DataFrame:
    return load_dataset(name)


# ---------------------------------------------------------------- sidebar: data and settings
st.sidebar.title("Forecasting Lab")
source = st.sidebar.radio("Data", ["Sample dataset", "Upload a CSV"], horizontal=True)
if source == "Sample dataset":
    name = st.sidebar.selectbox("Dataset", list(DATASETS), format_func=lambda n: PRESETS[n]["label"])
    df = get_dataset(name)
    preset = PRESETS[name]
else:
    up = st.sidebar.file_uploader("CSV with a 'timestamp' column", type="csv")
    if up is None:
        st.info("Upload a CSV with a `timestamp` column and one or more numeric columns, or pick a sample dataset.")
        st.stop()
    df = pd.read_csv(up, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    numeric = [c for c in df.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(df[c])]
    preset = dict(target=numeric[0], season=7, horizon=14, known=[], unit="", step="step")

columns = [c for c in df.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(df[c])]
target = st.sidebar.selectbox("Series to forecast (target)", columns, index=columns.index(preset["target"]))
others = [c for c in columns if c != target]
known = st.sidebar.multiselect(
    "Known-ahead inputs (covariates)", others, default=[k for k in preset["known"] if k in others],
    help="Columns whose future values you already know, like the train plan or planned maintenance. "
         "Only Timestral uses them.",
)
season = st.sidebar.number_input("Season length (steps)", 2, 400, preset["season"],
                                 help="How many steps before the pattern repeats: 7 for days in a week, 52 for weeks in a year.")
horizon = st.sidebar.slider("Horizon (steps to forecast)", 1, min(104, len(df) // 3), preset["horizon"])

st.sidebar.subheader("Methods")
use_timestral = st.sidebar.checkbox("Timestral", True, help=METHOD_HELP["timestral"])
model_label = st.sidebar.selectbox("Model size", list(MODELS), disabled=not use_timestral)
picked = {
    "seasonal_naive": st.sidebar.checkbox("Seasonal naive", True, help=METHOD_HELP["seasonal_naive"]),
    "naive": st.sidebar.checkbox("Naive", True, help=METHOD_HELP["naive"]),
    "moving_average": st.sidebar.checkbox("Moving average", False, help=METHOD_HELP["moving_average"]),
    "drift": st.sidebar.checkbox("Drift", False, help=METHOD_HELP["drift"]),
    "linear_trend": st.sidebar.checkbox("Linear trend (regression)", True, help=METHOD_HELP["linear_trend"]),
    "trend_plus_season": st.sidebar.checkbox("Trend + season (regression)", False,
                                             help=METHOD_HELP["trend_plus_season"]),
}


def build_methods(with_covariates: bool = True) -> list:
    methods = []
    if use_timestral:
        methods.append(Timestral(get_timestral(MODELS[model_label]), use_covariates=with_covariates))
    makers = {"seasonal_naive": lambda: SeasonalNaive(season), "naive": Naive,
              "moving_average": lambda: MovingAverage(season), "drift": Drift, "linear_trend": LinearTrend,
              "trend_plus_season": lambda: SeasonalRegression(season)}
    return methods + [makers[k]() for k, on in picked.items() if on]


explore, backtest_tab, future_tab, learn = st.tabs(
    ["1 · Explore the data", "2 · Compare methods", "3 · Forecast the future", "Glossary"]
)

# ---------------------------------------------------------------- 1. explore
with explore:
    st.subheader(f"{target}" + (f" ({preset['unit']})" if preset["unit"] else ""))
    st.caption("Look for the four building blocks: **level** (typical value), **trend** (slow drift), "
               "**seasonality** (a pattern that repeats on a calendar) and **noise** (what's left).")
    fig = go.Figure(go.Scatter(x=df["timestamp"], y=df[target], mode="lines", line=dict(color=PALETTE[0], width=1.5),
                               name=target))
    st.plotly_chart(style(fig, 360), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        # Seasonal profile: the average value at each position in the season.
        pos = np.arange(len(df)) % season
        profile = df.groupby(pos)[target].agg(["mean", "min", "max"])
        fig = go.Figure([
            go.Scatter(x=profile.index, y=profile["max"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=profile.index, y=profile["min"], line=dict(width=0), fill="tonexty",
                       fillcolor="rgba(37,125,224,0.15)", name="range"),
            go.Scatter(x=profile.index, y=profile["mean"], line=dict(color=PALETTE[0], width=2), name="average"),
        ])
        st.plotly_chart(style(fig, 300, f"Seasonal profile: average by position in a {season}-step season"),
                        width="stretch")
        st.caption("A strong shape here means a strong season. A flat line means no seasonality at this length.")
    with c2:
        # Trend: a moving average over one full season smooths the season away.
        trend = df[target].rolling(season, center=True).mean()
        fig = go.Figure([
            go.Scatter(x=df["timestamp"], y=df[target], line=dict(color=MUTED, width=1), name=target),
            go.Scatter(x=df["timestamp"], y=trend, line=dict(color=PALETTE[1], width=2.5), name="trend"),
        ])
        st.plotly_chart(style(fig, 300, f"Trend: {season}-step moving average"), width="stretch")
        st.caption("Averaging over one full season cancels the seasonal pattern and leaves the trend.")

    if others:
        st.markdown("**Other columns**")
        for col in others:
            fig = go.Figure(go.Scatter(x=df["timestamp"], y=df[col], line=dict(color=PALETTE[2], width=1), name=col))
            st.plotly_chart(style(fig, 180, col), width="stretch")
    with st.expander("Raw data"):
        st.dataframe(df, width="stretch", hide_index=True)

# ---------------------------------------------------------------- 2. compare
with backtest_tab:
    st.caption("A **backtest** hides a stretch of data, asks each method to forecast it from what came before, "
               "and scores the forecast against what really happened. No method sees the answers.")
    min_origin = season + 2
    origin = st.slider(
        "Forecast made at (move this to test other points in time)",
        min_value=df["timestamp"].iloc[min_origin].to_pydatetime(),
        max_value=df["timestamp"].iloc[len(df) - horizon].to_pydatetime(),
        value=df["timestamp"].iloc[len(df) - horizon].to_pydatetime(),
        format="YYYY-MM-DD",
    )
    cut = int(np.searchsorted(df["timestamp"].to_numpy(), np.datetime64(origin)))
    window = df.iloc[: cut + horizon]
    compare_cov = st.toggle("Also run Timestral without the known-ahead inputs", value=False,
                            disabled=not (use_timestral and known),
                            help="Shows how much the covariates help.")

    methods = build_methods()
    if compare_cov and use_timestral and known:
        methods.insert(1, Timestral(get_timestral(MODELS[model_label]), use_covariates=False))
    if not methods:
        st.warning("Pick at least one method in the sidebar.")
        st.stop()

    with st.spinner("Forecasting..."):
        results, table = compare(window, methods, [target], horizon, season, known_covariates=known)

    hist = window.iloc[:-horizon].tail(max(2 * season, 4 * horizon))
    ranged = [r.method for r in results if r.prediction.quantiles is not None]
    band_for = st.radio("Show the 80% range of", ranged, horizontal=True,
                        help="Methods that give a range of outcomes, not just one number. About 8 in 10 real "
                             "values should land inside a good 80% range.") if ranged else None
    fig = go.Figure(go.Scatter(x=hist["timestamp"], y=hist[target], line=dict(color=MUTED, width=1.2),
                               name="history"))
    for r in results:
        p, c = r.prediction, color(r.method)
        dash = "dot" if r.method == "timestral(no covariates)" else None
        if r.method == band_for:
            rgb = tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
            fig.add_trace(go.Scatter(x=r.timestamps, y=p.quantile(0.9)[0], line=dict(width=0), showlegend=False,
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=r.timestamps, y=p.quantile(0.1)[0], line=dict(width=0), fill="tonexty",
                                     fillcolor=f"rgba{rgb + (0.18,)}", name=f"{r.method} 80% range",
                                     hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=r.timestamps, y=p.point[0], name=r.method,
                                 line=dict(color=c, width=2.5 if r.method == band_for else 1.5, dash=dash)))
    fig.add_trace(go.Scatter(x=results[0].timestamps, y=results[0].actuals[0], name="actual",
                             line=dict(color=INK, width=2)))
    fig.add_vline(x=results[0].timestamps[0], line=dict(color=MUTED, dash="dot", width=1))
    st.plotly_chart(style(fig, 460), width="stretch")

    best = table.iloc[0]
    sn = table[table["method"].str.startswith("seasonal_naive")]
    msg = f"**Best here: {best['method']}**, missing by {best['MAE']:,.0f} on average (MASE {best['MASE']:.2f})."
    if len(sn) and best["method"] != sn.iloc[0]["method"]:
        msg += f" Seasonal naive, the baseline to beat, had MASE {sn.iloc[0]['MASE']:.2f}."
    st.markdown(msg)
    show = table.drop(columns="target").set_index("method").astype(float)
    show.insert(0, "rank", range(1, len(show) + 1))
    st.dataframe(show.map(lambda v: "–" if pd.isna(v) else f"{v:,.3f}".rstrip("0").rstrip(".")),
                 width="stretch")
    st.caption("Ranked by MASE, best first. A dash means the method gives no range, so that score doesn't apply.")
    with st.expander("What do these scores mean?"):
        for k, v in METRIC_HELP.items():
            st.markdown(f"- **{k}**: {v}")
    st.download_button("Download forecasts (CSV)", pd.concat([r.to_frame() for r in results]).to_csv(index=False),
                       file_name="backtest_forecasts.csv")

    regs = [(m, r) for m, r in zip(methods, results) if isinstance(m, (LinearTrend, SeasonalRegression))]
    if regs:
        with st.expander("Inside the regression: the numbers behind the line", expanded=False):
            st.markdown(
                "Regression finds the straight line through the history with the smallest **SSE** (sum of squared "
                "errors). With x = time step (0, 1, 2, ...) and y = the series, these are the same steps as the "
                "course workbook *Simple Linear Regression: Under the Hood*:\n\n"
                "- **Slope** = Σ(Yi − Ybar)(Xi − Xbar) / Σ(Xi − Xbar)², the change per step\n"
                "- **Intercept** = Ybar − Slope · Xbar, the line's value at step 0\n"
                "- **Yhat** = Intercept + Slope · x, the fitted line, extended into the forecast\n"
                "- **SSTo** = Σ(Yi − Ybar)², total variation; **SSR** = Σ(Yhat − Ybar)², the part the line explains; "
                "**SSE** = Σ(Yi − Yhat)², the part it doesn't. SSTo = SSR + SSE.\n"
                "- **R²** = SSR / SSTo, the share of variation explained; **MSE** = SSE / (n − 2), the typical "
                "squared miss, which also sets the width of the forecast range.\n\n"
                "*Trend + season* adds one 0/1 column per position in the season, so it has more x columns "
                "(k coefficients) and MSE = SSE / (n − k)."
            )
            rows = {m.name: m.fit[0] for m, _ in regs}
            fits = pd.DataFrame(rows).T.reindex(columns=["n", "Slope", "Intercept", "R2", "SSR", "SSE", "SSTo",
                                                         "MSE"]).rename(columns={"R2": "R²"})
            fmt = {"n": "{:,.0f}", "Slope": "{:,.2f}", "Intercept": "{:,.0f}", "R²": "{:.3f}"}
            st.dataframe(fits.apply(lambda col: col.map(
                lambda v: "–" if pd.isna(v) else fmt.get(col.name, "{:,.0f}").format(v))), width="stretch")
            st.caption("Sums of squares are in squared units (carloads², cars²), so they get large. R² has no units. "
                       "Trend + season has no single intercept: its season terms play that role.")
            for m, r in regs:
                train, fitted = window.iloc[:-horizon], m.fitted[0]
                fig = go.Figure([
                    go.Scatter(x=train["timestamp"], y=train[target], line=dict(color=MUTED, width=1), name="y"),
                    go.Scatter(x=train["timestamp"], y=fitted, line=dict(color=color(m.name), width=2),
                               name="Yhat (fitted)"),
                    go.Scatter(x=r.timestamps, y=r.prediction.point[0], line=dict(color=color(m.name), width=2,
                                                                                  dash="dot"), name="forecast"),
                ])
                st.plotly_chart(style(fig, 260, f"{m.name}: fitted on the history (R² = {m.fit[0]['R2']:.2f})"),
                                width="stretch")

# ---------------------------------------------------------------- 3. future
with future_tab:
    if not use_timestral:
        st.info("Turn on Timestral in the sidebar to forecast the future.")
    else:
        st.caption("No hidden answers now: Timestral forecasts past the last data point. The band shows how sure it is.")
        future_known = known
        if known:
            st.caption("Known-ahead inputs need future values, which the sample data doesn't have past its last row, "
                       "so this tab forecasts without them.")
            future_known = []
        r = forecast_future(df, Timestral(get_timestral(MODELS[model_label])), [target], horizon,
                            known_covariates=future_known)
        p = r.prediction
        hist = df.tail(max(2 * season, 4 * horizon))
        fig = go.Figure([
            go.Scatter(x=hist["timestamp"], y=hist[target], line=dict(color=MUTED, width=1.2), name="history"),
            go.Scatter(x=r.timestamps, y=p.quantile(0.99)[0], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=r.timestamps, y=p.quantile(0.01)[0], line=dict(width=0), fill="tonexty",
                       fillcolor="rgba(37,125,224,0.10)", name="98% band"),
            go.Scatter(x=r.timestamps, y=p.quantile(0.9)[0], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            go.Scatter(x=r.timestamps, y=p.quantile(0.1)[0], line=dict(width=0), fill="tonexty",
                       fillcolor="rgba(37,125,224,0.25)", name="80% band"),
            go.Scatter(x=r.timestamps, y=p.point[0], line=dict(color=PALETTE[0], width=2.5), name="median forecast"),
        ])
        st.plotly_chart(style(fig, 460), width="stretch")
        table = r.to_frame().drop(columns=["method", "target"]).round(0)
        if (table["timestamp"] == table["timestamp"].dt.normalize()).all():
            table["timestamp"] = table["timestamp"].dt.date
        st.dataframe(table, width="stretch", hide_index=True)

# ---------------------------------------------------------------- glossary
with learn:
    st.markdown("""
**Time series**: a value measured at regular steps, like carloads per week or cars per day.

**Context / history**: the past values a method gets to look at. **Horizon**: how many steps ahead it forecasts.

**Season length**: how many steps before the pattern repeats. 7 for days of the week, 52 for weeks of a year.

**Baseline**: a simple method every forecast should beat. If a complex method can't beat *seasonal naive*,
it isn't worth its complexity.

**Backtest**: hide the end of the data, forecast it, compare. The *Forecast made at* slider lets you repeat this at
any point in history. Try putting it just before a peak.

**Point forecast vs. probabilistic forecast**: the baselines give one number per step. Timestral gives 21
**quantiles** per step. The 0.5 quantile is the median (the line); the band from 0.1 to 0.9 is where it expects the
real value 80% of the time.

**Covariates**: extra columns that help. *Known-ahead* covariates (train plan, planned maintenance, holidays) are
known for the future too. Timestral reads them but doesn't forecast them.

**Regression**: fit a line (or a sum of terms) to the history by least squares, then extend it. *Linear trend*
uses time as the only x; *trend + season* adds a term for each week of the year or day of the week. Same idea
as the course workbook, with more x columns.

**Foundation model, zero-shot**: Timestral was pretrained on a huge number of time series and is used as is,
without training on your data.

**Things to try**
- Weekly carloads, target *coal*: why does seasonal naive do badly? (Look at the trend chart.)
- Daily yard: switch the toggle in tab 2 to see Timestral with and without the train plan.
- Shrink the history by moving the slider far left. How little data does Timestral need to find the season?
- Move between model sizes. Is the bigger model worth it on this data?
- Chemicals: the simple trend line ties with Timestral. Why? (Look at the data: it really is a line plus noise.)
- Grain: the trend line fails, trend + season does well. Open *Inside the regression* to see R² for each.
""")
    for k, v in METHOD_HELP.items():
        st.markdown(f"- **{k}**: {v}")
