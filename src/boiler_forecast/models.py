"""Training and forecasting of the gradient-boosted trees (LightGBM), and the
price-rank benchmark, which is trained on the same quarters."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from boiler_forecast.features import market_day_quarters


def training_quarters(
    quarters: pd.DataFrame, train_days: list[pd.Timestamp], min_actual_minutes: int
) -> pd.Series:
    """Which rows of `quarters` a model is trained on: the quarters of
    `train_days` whose load was measured from at least `min_actual_minutes`
    one-minute values, the same quarters that would be scored.

    `quarters` has columns `market_day`, `actual_mw` and `actual_minutes`.
    Returns a boolean mask and prints how many quarters of the training days
    were left out.
    """
    in_window = quarters["market_day"].isin(train_days)
    measured = quarters["actual_mw"].notna() & (
        quarters["actual_minutes"] >= min_actual_minutes
    )
    keep = in_window & measured
    print(
        f"training_quarters: {keep.sum()} of {in_window.sum()} quarters kept; "
        f"{(in_window & ~measured).sum()} without load measured from at least "
        f"{min_actual_minutes} minutes"
    )
    return keep


def lightgbm_forecast(
    train: pd.DataFrame,
    forecast: pd.DataFrame,
    columns: list[str],
    params: dict,
) -> np.ndarray:
    """Train LightGBM on the load (MW) of the `train` quarters and forecast the
    load (MW) of the `forecast` quarters.

    The target is the load itself, with no adjustment for the growth of the
    boiler fleet: trees cannot forecast above the loads seen in training.
    Both frames have the feature `columns`, and `train` also `actual_mw`.
    `params` are LightGBM parameters from the config; training uses
    LightGBM's defaults otherwise.
    """
    data = lgb.Dataset(train[columns], label=train["actual_mw"])
    model = lgb.train({**params, "verbose": -1}, data)
    return model.predict(forecast[columns])


def price_rank_benchmark(
    train: pd.DataFrame, forecast: pd.DataFrame, level: np.ndarray, n_bins: int
) -> np.ndarray:
    """Benchmark forecast (MW) of the `forecast` quarters from the rank of
    each quarter's price within its market day: the recent load level times
    the typical share of the day's mean load in quarters of that rank. Unlike
    the benchmarks of the same time on earlier days, it follows the cheap
    quarters as they move from day to day.

    1. Each `train` quarter's load is divided by the mean load of its market
       day (over the day's training quarters).
    2. The price rank is scaled to `n_bins` equal bins, so that 92- and
       100-quarter days fit the same bins: a quarter of rank r on a day of n
       quarters is in bin floor((r - 0.5) / n * n_bins).
    3. The share of a bin is the mean of the load ratios of the training
       quarters in it.
    4. The forecast is `level` (one value per forecast quarter, the recent
       load level of features.load_level) times the share of the quarter's
       bin.

    Both frames have `market_day` and `price_rank`, and `train` also
    `actual_mw`. Raises if a forecast quarter falls in a bin without training
    quarters, rather than leave its forecast missing.
    """

    def bins(frame: pd.DataFrame) -> np.ndarray:
        quarters = market_day_quarters(frame["market_day"])
        return np.floor((frame["price_rank"].to_numpy() - 0.5) / quarters * n_bins)

    day_mean = train.groupby("market_day")["actual_mw"].transform("mean")
    ratio = train["actual_mw"] / day_mean
    shares = ratio.groupby(bins(train)).mean()
    share = shares.reindex(bins(forecast)).to_numpy()
    if np.isnan(share).any():
        raise ValueError("price_rank_benchmark: a price rank bin has no training data")
    return level * share
