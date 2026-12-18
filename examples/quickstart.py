"""The whole idea in 25 lines: hide the last quarter of grain carloads, forecast it, score it.

Run: python examples/quickstart.py
"""

from ts_forecast import SeasonalNaive, Timestral, compare, load_dataset
from ts_forecast.plot import plot_comparison

df = load_dataset("weekly_carloads")  # weekly carloads by commodity, 5 years
print(df.tail())

methods = [
    Timestral.from_pretrained("mistralai/Timestral-5M"),  # downloads 21 MB of weights once
    SeasonalNaive(season=52),  # "same week last year": the baseline to beat
]

# Hide the last 13 weeks (one quarter), forecast them, compare to what really happened.
results, table = compare(df, methods, targets=["grain"], horizon=13, season=52)
print(table.round(3).to_string(index=False))

timestral = results[0].prediction
print("Timestral median for the next 3 weeks:", timestral.point[0, :3].round())
print("80% range for week 1:", timestral.quantile(0.1)[0, 0].round(), "to", timestral.quantile(0.9)[0, 0].round())

plot_comparison(df, results, "grain", "outputs/quickstart_grain.png")
print("Chart: outputs/quickstart_grain.png")
