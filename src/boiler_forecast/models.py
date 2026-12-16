"""Training and forecasting of the gradient-boosted trees (LightGBM)."""

import lightgbm as lgb
import numpy as np
import pandas as pd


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
