"""Draw Figure 4.2 of the thesis: the electric boiler load and the day-ahead
price over the development period.

Reads data/interim/quarter_hourly.parquet (built by
scripts/build_quarter_hourly.py) and config/experiment.yaml, and saves
figures/load_and_price.svg in the project's plot style, 15 cm wide. Each panel
shows the daily means by market day and their centred 7-day means.

Only the market days of the development period are drawn, so the test period
stays unseen. Quarters with load measured from fewer than
`evaluation.min_actual_minutes` minutes are missing, as in the experiments.

Usage: uv run python scripts/plot_load_and_price.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from boiler_forecast.features import market_day
from boiler_forecast.plotting import BLUE, RED, WIDTH_INCHES, apply_style
from boiler_forecast.quarter_hourly import mask_short_quarters

ROOT = Path(__file__).resolve().parents[1]
HEIGHT_CM = 9.5
# A day needs load in at least this share of its quarters to get a daily mean.
MIN_LOAD_SHARE = 0.9
# The 7-day mean needs at least this many days with a daily mean.
MIN_DAYS = 5
# The first market day with day-ahead prices for every 15 minutes, not hours.
QUARTER_HOURLY_PRICES = pd.Timestamp("2025-10-01")


def daily_means(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    """The mean load (MW) and day-ahead price (EUR/MWh) of each market day of
    the development period, from the quarter-hourly table. The load of a day
    with too few measured quarters is missing."""
    period = config["periods"]["development"]
    table = mask_short_quarters(table, config["evaluation"]["min_actual_minutes"])
    day = market_day(table["timestamp"])
    in_period = (day >= period["start"]) & (day < period["end"])
    by_day = table[in_period].groupby(day[in_period])
    daily = by_day[["load_mw", "price_eur_mwh"]].mean()
    load_share = by_day["load_mw"].count() / by_day.size()
    daily["load_mw"] = daily["load_mw"].where(load_share >= MIN_LOAD_SHARE)
    return daily


def plot_load_and_price(daily: pd.DataFrame, path: Path) -> None:
    """Plot the columns of daily_means, load above price, and save to `path`."""
    apply_style()
    # The dates are market days without a time zone, so no shift to Finnish time.
    plt.rcParams["timezone"] = "UTC"
    figure, axes = plt.subplots(
        2, 1, figsize=(WIDTH_INCHES, HEIGHT_CM / 2.54), sharex=True
    )
    panels = [
        ("load_mw", "Electric boiler load (MW)", BLUE),
        ("price_eur_mwh", "Day-ahead price (€/MWh)", RED),
    ]
    for ax, (column, title, colour) in zip(axes, panels, strict=True):
        values = daily[column]
        weekly = values.rolling(7, center=True, min_periods=MIN_DAYS).mean()
        ax.plot(values, "-", color=colour, linewidth=0.7, alpha=0.6, label="Daily mean")
        ax.plot(weekly, "-", color=colour, linewidth=2, label="7 day average")
        ax.set_title(title)
        # From zero, or from the lowest daily mean: a few prices are below zero.
        ax.set_ylim(bottom=min(0, values.min()))
        # A non-breaking space as the thousands separator, as in the thesis.
        ax.yaxis.set_major_formatter(
            lambda value, _: f"{value:,.0f}".replace(",", "\u00a0")
        )
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 0.98),
            ncols=2,
            frameon=False,
            borderaxespad=0,
        )
    axes[1].axvline(QUARTER_HOURLY_PRICES, color="grey", linestyle="--", linewidth=1)
    axes[1].annotate(
        "15-minute prices\nfrom 1 October 2025",
        xy=(QUARTER_HOURLY_PRICES, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        va="top",
    )
    axes[1].set_xlim(daily.index[0], daily.index[-1])
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    print(f"saved {path}")


if __name__ == "__main__":
    config_path = ROOT / "config" / "experiment.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    table = pd.read_parquet(ROOT / "data" / "interim" / "quarter_hourly.parquet")
    daily = daily_means(table, config)
    print(
        f"{len(daily)} market days, {daily.index[0].date()} to "
        f"{daily.index[-1].date()}; {daily['load_mw'].isna().sum()} without a "
        f"daily mean load"
    )
    plot_load_and_price(daily, ROOT / "figures" / "load_and_price.svg")
