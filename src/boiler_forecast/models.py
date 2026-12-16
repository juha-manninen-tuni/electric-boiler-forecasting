"""Training and forecasting of the model families (LightGBM, LASSO, MLP) and of
the price-rank benchmark, which is trained on the same quarters."""

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoLarsIC, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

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


def asinh_transform(train: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The variance-stabilising transform of the LEAR model (Lago et al.
    2021, `epftoolbox`'s "Invariant" scaler), column by column:
    asinh((x - median) / MAD), with the median and the MAD of the `train`
    rows. The MAD is scaled by 1 / 0.6745, the third quartile of the standard
    normal distribution, as in `statsmodels.robust.mad`, so that it estimates
    the standard deviation of normal data.
    """
    median = np.median(train, axis=0)
    mad = np.median(np.abs(train - median), axis=0) / 0.6744897501960817
    return np.arcsinh((values - median) / mad)


def lasso_forecast(
    train: pd.DataFrame,
    forecast: pd.DataFrame,
    columns: list[str],
    penalty: str,
    price_transform: str,
) -> np.ndarray:
    """Train one linear model per Finnish clock quarter on the load (MW) of the
    `train` quarters and forecast the load (MW) of the `forecast` quarters.

    A clock quarter (hour and minute) has its own model, as in the LEAR model
    of Lago et al. (2021), which has one per hour: 96 models, and on a 92- or
    100-quarter day each quarter uses the model of its clock time. Within a
    model `hour` and `minute` are constant, so they are not inputs. Of the
    feature `columns`, `weekday` becomes six 0/1 dummies (Monday is left out,
    so that the dummies and the intercept are not collinear) and `holiday` is
    a 0/1 dummy. The other columns are continuous; price columns (ending in
    `_eur_mwh`) first go through asinh_transform if `price_transform` is
    "asinh". The continuous inputs are standardised; the dummies are not, as
    in LEAR. The transform and the scaler use the training rows only.

    `penalty` "aic" fits LASSO with the penalty chosen by AIC along the LARS
    path (`LassoLarsIC`) at every refit; LEAR then refits with coordinate
    descent, which is left out here. `penalty` "none" fits ordinary least
    squares on the same inputs. Training rows with a missing input are left
    out and forecast rows with one get a missing forecast; prints how many.
    Both frames have the `columns` and `hour` and `minute`, and `train` also
    `actual_mw`.
    """
    inputs = [c for c in columns if c not in ("hour", "minute", "weekday")]
    prices = [inputs.index(c) for c in inputs if c.endswith("_eur_mwh")]
    continuous = [i for i, c in enumerate(inputs) if c != "holiday"]

    def design(frame: pd.DataFrame) -> np.ndarray:
        x = frame[inputs].to_numpy(dtype=float)
        if "weekday" in columns:
            days = frame["weekday"].to_numpy()[:, None] == np.arange(1, 7)
            x = np.hstack([x, days.astype(float)])
        return x

    def clock(frame: pd.DataFrame) -> np.ndarray:
        return (frame["hour"] * 4 + frame["minute"] // 15).to_numpy()

    x_train, x_forecast = design(train), design(forecast)
    y_train = train["actual_mw"].to_numpy()
    clock_train, clock_forecast = clock(train), clock(forecast)
    ok_train = ~np.isnan(x_train).any(axis=1)
    ok_forecast = ~np.isnan(x_forecast).any(axis=1)
    result = np.full(len(forecast), np.nan)
    for quarter in np.unique(clock_forecast[ok_forecast]):
        rows = ok_train & (clock_train == quarter)
        x, y = x_train[rows], y_train[rows]
        targets = ok_forecast & (clock_forecast == quarter)
        x_new = x_forecast[targets]
        if price_transform == "asinh" and prices:
            x_new[:, prices] = asinh_transform(x[:, prices], x_new[:, prices])
            x[:, prices] = asinh_transform(x[:, prices], x[:, prices])
        scaler = StandardScaler().fit(x[:, continuous])
        x[:, continuous] = scaler.transform(x[:, continuous])
        x_new[:, continuous] = scaler.transform(x_new[:, continuous])
        model = LassoLarsIC(criterion="aic") if penalty == "aic" else LinearRegression()
        result[targets] = model.fit(x, y).predict(x_new)
    print(
        f"lasso_forecast: {(~ok_train).sum()} training quarters and "
        f"{(~ok_forecast).sum()} forecast quarters left out for missing inputs"
    )
    return result


# The values of the calendar columns that the MLP gets as 0/1 dummies.
DUMMY_VALUES = {"hour": range(24), "minute": (0, 15, 30, 45), "weekday": range(7)}


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
    hidden_layer_sizes: list[int],
    max_iter: int,
    seed: int,
) -> np.ndarray:
    """Fit one network with the given seed and forecast `x_new`.

    Run in a joblib worker. BLAS is limited to one thread, so that the
    result does not depend on how many workers run at once. Reaching
    `max_iter` epochs is the fixed training length, not a failure, so its
    ConvergenceWarning is not shown.
    """
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = MLPRegressor(
            hidden_layer_sizes=tuple(hidden_layer_sizes),
            max_iter=max_iter,
            random_state=seed,
        )
        return model.fit(x, y).predict(x_new)


def mlp_forecast(
    train: pd.DataFrame,
    forecast: pd.DataFrame,
    columns: list[str],
    settings: dict,
) -> np.ndarray:
    """Train a neural network (scikit-learn's MLPRegressor) on the load (MW) of
    the `train` quarters, one row per quarter, and forecast the load (MW) of
    the `forecast` quarters.

    Of the feature `columns`, `hour`, `minute` and `weekday` become 0/1
    dummies (one per value) and `holiday` is a 0/1 dummy. The other columns
    are continuous; price columns (ending in `_eur_mwh`) first go through
    asinh_transform if `settings["price_transform"]` is "asinh", as for LASSO.
    The continuous inputs and the target are standardised; the dummies are not.
    The transform and the scalers use the training rows only.

    `settings` (the config's `mlp`) fixes the architecture
    (`hidden_layer_sizes`), the number of epochs (`max_iter`) and the
    `seeds`: one network is fitted per seed and the forecasts are averaged,
    because a single network varies from seed to seed. The settings are not
    tuned, and there is no early stopping, which would hold out a random
    sample of rows rather than the latest days; scikit-learn stops before
    `max_iter` only when the training loss stops improving. The loss is the
    squared error, the only one MLPRegressor offers for a real-valued target,
    so the MLP forecasts the conditional mean. `settings["n_jobs"]` networks
    are fitted at once; it does not change the result. Training rows with a
    missing input are left out and forecast rows with one get a missing
    forecast; prints how many.
    """
    dummies = [c for c in columns if c in DUMMY_VALUES]
    continuous = [c for c in columns if c not in DUMMY_VALUES and c != "holiday"]
    prices = [i for i, c in enumerate(continuous) if c.endswith("_eur_mwh")]

    def design(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        parts = [
            frame[c].to_numpy()[:, None] == np.array(list(DUMMY_VALUES[c]))
            for c in dummies
        ]
        if "holiday" in columns:
            parts.append(frame[["holiday"]].to_numpy())
        return frame[continuous].to_numpy(dtype=float), np.hstack(parts).astype(float)

    x, x_dummies = design(train)
    x_new, x_new_dummies = design(forecast)
    ok_train = ~np.isnan(x).any(axis=1)
    ok_forecast = ~np.isnan(x_new).any(axis=1)
    x, x_dummies = x[ok_train], x_dummies[ok_train]
    x_new, x_new_dummies = x_new[ok_forecast], x_new_dummies[ok_forecast]
    y = train["actual_mw"].to_numpy()[ok_train]
    if settings["price_transform"] == "asinh" and prices:
        x_new[:, prices] = asinh_transform(x[:, prices], x_new[:, prices])
        x[:, prices] = asinh_transform(x[:, prices], x[:, prices])
    scaler = StandardScaler().fit(x)
    x = np.hstack([scaler.transform(x), x_dummies])
    x_new = np.hstack([scaler.transform(x_new), x_new_dummies])
    y_mean, y_std = y.mean(), y.std()

    forecasts = Parallel(n_jobs=settings["n_jobs"])(
        delayed(fit_mlp)(
            x,
            (y - y_mean) / y_std,
            x_new,
            settings["hidden_layer_sizes"],
            settings["max_iter"],
            seed,
        )
        for seed in settings["seeds"]
    )
    result = np.full(len(forecast), np.nan)
    result[ok_forecast] = np.mean(forecasts, axis=0) * y_std + y_mean
    print(
        f"mlp_forecast: {(~ok_train).sum()} training quarters and "
        f"{(~ok_forecast).sum()} forecast quarters left out for missing inputs"
    )
    return result
