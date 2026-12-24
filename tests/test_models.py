"""Tests of the training quarters, the model families (LightGBM, linear, MLP)
and the price-rank benchmark, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from boiler_forecast.features import forecast_quarters
from boiler_forecast.models import (
    asinh_transform,
    combine_stages,
    complete_days,
    lasso_forecast,
    lightgbm_forecast,
    mlp_forecast,
    price_rank_benchmark,
    training_quarters,
    two_stage_forecast,
)

LIGHTGBM = {"seed": 0, "deterministic": True, "num_threads": 1, "objective": "l1"}


def test_training_quarters_need_a_training_day_and_enough_minutes():
    days = pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"])
    quarters = pd.DataFrame(
        {
            "market_day": days,
            "actual_mw": [1.0, np.nan, 1.0, 1.0],
            "actual_minutes": [15, 0, 11, 15],
        }
    )
    keep = training_quarters(quarters, [pd.Timestamp("2025-01-01")], 12)
    assert list(keep) == [True, False, False, False]


def rank_day(day: str, ranks: list[float], load: list[float] | None = None):
    """One market day of quarters with price ranks and, for training, load."""
    frame = pd.DataFrame({"market_day": pd.Timestamp(day), "price_rank": ranks})
    if load is not None:
        frame["actual_mw"] = load
    return frame


def test_price_rank_benchmark_puts_the_level_in_the_cheap_half_of_a_100_quarter_day():
    # Two training days of 96 quarters: the boilers run at 2 x the day's mean
    # in the 48 cheapest quarters and are off in the others.
    ranks = list(range(1, 97))
    load = [100.0 if r <= 48 else 0.0 for r in ranks]
    train = pd.concat(
        [rank_day("2025-01-01", ranks, load), rank_day("2025-01-02", ranks, load)]
    )
    # The 100-quarter day: ranks 1 to 50 are the cheaper half.
    forecast = rank_day("2025-10-26", list(range(1, 101)))
    level = np.full(100, 30.0)
    result = price_rank_benchmark(train, forecast, level, n_bins=2)
    assert list(result) == [60.0] * 50 + [0.0] * 50


def test_price_rank_benchmark_fills_every_bin_from_hourly_prices_with_24_bins():
    # A training day with one price per hour: four quarters share each rank.
    ranks = [4 * h + 2.5 for h in range(24) for _ in range(4)]
    load = [float(h) for h in range(24) for _ in range(4)]
    train = rank_day("2025-09-01", ranks, load)
    forecast = rank_day("2025-10-01", list(range(1, 97)))
    result = price_rank_benchmark(train, forecast, np.ones(96), n_bins=24)
    # Bin b holds hour b, whose load ratio is b / 11.5 (the day's mean load).
    expected = [h / 11.5 for h in range(24) for _ in range(4)]
    assert np.allclose(result, expected)


def test_price_rank_benchmark_refuses_bins_without_training_data():
    ranks = [4 * h + 2.5 for h in range(24) for _ in range(4)]
    train = rank_day("2025-09-01", ranks, [1.0] * 96)
    forecast = rank_day("2025-10-01", list(range(1, 97)))
    with pytest.raises(ValueError, match="no training data"):
        price_rank_benchmark(train, forecast, np.ones(96), n_bins=96)


def lightgbm_data(rows: int, seed: int) -> pd.DataFrame:
    """Load that is on (100 MW) when the price is low and off otherwise."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({"hour": rng.integers(0, 24, rows)})
    data["price_eur_mwh"] = rng.uniform(-10, 200, rows)
    data["actual_mw"] = np.where(data["price_eur_mwh"] < 50, 100.0, 0.0)
    return data


def test_lightgbm_gives_the_same_forecast_for_the_same_input():
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    columns = ["hour", "price_eur_mwh"]
    first = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    second = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    np.testing.assert_array_equal(first, second)


def test_lightgbm_tree_settings_reach_the_model():
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    columns = ["hour", "price_eur_mwh"]
    default = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    smaller_trees = {"num_leaves": 15, "learning_rate": 0.05, "num_iterations": 400}
    other = lightgbm_forecast(train, forecast, columns, {**LIGHTGBM, **smaller_trees})
    assert not np.array_equal(default, other)


def test_lightgbm_l1_objective_forecasts_the_median_not_the_mean():
    # One training quarter in ten has a spike of 1000 MW instead of its on or
    # off load. The median ignores the spikes; the mean (L2) is pulled up.
    train, forecast = lightgbm_data(2000, seed=0), lightgbm_data(200, seed=1)
    train.loc[train.index % 10 == 0, "actual_mw"] = 1000.0
    columns = ["hour", "price_eur_mwh"]
    l1 = lightgbm_forecast(train, forecast, columns, LIGHTGBM)
    l2 = lightgbm_forecast(train, forecast, columns, {**LIGHTGBM, "objective": "l2"})
    on_or_off = np.isclose(l1, 100, atol=1) | np.isclose(l1, 0, atol=1)
    assert on_or_off.mean() > 0.9
    assert l2.mean() > l1.mean() + 50


def linear_data(days: int, seed: int) -> pd.DataFrame:
    """Quarters of `days` market days. The load is the clock quarter number
    (0 to 95) times load_d2_mw, so each clock quarter has its own slope; the
    price has no effect."""
    rng = np.random.default_rng(seed)
    rows = days * 96
    data = pd.DataFrame(
        {
            "hour": np.tile(np.repeat(np.arange(24), 4), days),
            "minute": np.tile([0, 15, 30, 45], days * 24),
            "weekday": np.repeat(np.arange(days) % 7, 96),
            "holiday": np.repeat((np.arange(days) % 30 == 0).astype(int), 96),
            "load_d2_mw": rng.uniform(0, 100, rows),
            "price_eur_mwh": rng.uniform(-20, 300, rows),
        }
    )
    clock = data["hour"] * 4 + data["minute"] // 15
    data["actual_mw"] = clock * data["load_d2_mw"]
    return data


LINEAR_COLUMNS = ["hour", "minute", "weekday", "holiday", "load_d2_mw", "price_eur_mwh"]


def test_linear_model_fits_one_model_per_clock_quarter():
    train = linear_data(60, seed=0)
    # A 100-quarter day repeats the clock quarters 03:00 to 03:45, which use
    # the same models.
    forecast = linear_data(1, seed=1)
    forecast = pd.concat([forecast, forecast[forecast["hour"] == 3]])
    result = lasso_forecast(train, forecast, LINEAR_COLUMNS, "none", "asinh")
    assert len(result) == 100
    np.testing.assert_allclose(result, forecast["actual_mw"], atol=1e-6)


def test_lasso_leaves_out_an_input_without_effect():
    train = linear_data(120, seed=0)
    train["actual_mw"] += np.random.default_rng(2).normal(0, 1, len(train))
    forecast = linear_data(1, seed=1)
    result = lasso_forecast(train, forecast, LINEAR_COLUMNS, "aic", "asinh")
    assert np.abs(result - forecast["actual_mw"]).mean() < 1


def test_interaction_lets_a_linear_model_learn_a_product():
    # The price lowers the load more when the load two days before is higher.
    def with_product(frame):
        product = frame["price_eur_mwh"] * frame["load_d2_mw"]
        return frame.assign(actual_mw=500 - 0.1 * product)

    train = with_product(linear_data(120, seed=0))
    forecast = with_product(linear_data(1, seed=1))
    inputs = ["price_eur_mwh", "load_d2_mw"]
    errors = [
        np.abs(
            lasso_forecast(train, forecast, LINEAR_COLUMNS, "none", "none", interaction)
            - forecast["actual_mw"]
        ).mean()
        for interaction in (None, inputs)
    ]
    assert errors[1] < 1e-6 < 1 < errors[0]


def test_asinh_transform_uses_the_median_and_mad_of_the_training_rows():
    train = np.array([[0.0], [10.0], [20.0], [30.0], [40.0]])
    # Median 20, median absolute deviation 10, scaled to 10 / 0.6745.
    values = np.array([[20.0], [50.0]])
    expected = np.arcsinh((values - 20) / (10 / 0.6744897501960817))
    np.testing.assert_allclose(asinh_transform(train, values), expected)


def test_linear_model_is_fitted_on_the_training_rows_only():
    train = linear_data(60, seed=0)
    train["actual_mw"] += np.random.default_rng(2).normal(0, 1, len(train))
    forecast = linear_data(1, seed=1)
    alone = lasso_forecast(train, forecast, LINEAR_COLUMNS, "aic", "asinh")
    # An extreme extra forecast row must not change the other forecasts.
    extreme = forecast.iloc[[0]].assign(load_d2_mw=1e6, price_eur_mwh=1e6)
    together = lasso_forecast(
        train, pd.concat([forecast, extreme]), LINEAR_COLUMNS, "aic", "asinh"
    )
    np.testing.assert_array_equal(together[:96], alone)


def test_linear_model_leaves_out_rows_with_missing_inputs(capsys):
    train = linear_data(60, seed=0)
    train.loc[5, "load_d2_mw"] = np.nan
    forecast = linear_data(1, seed=1)
    forecast.loc[7, "price_eur_mwh"] = np.nan
    result = lasso_forecast(train, forecast, LINEAR_COLUMNS, "none", "asinh")
    assert np.isnan(result[7])
    assert not np.isnan(np.delete(result, 7)).any()
    assert "1 training quarters and 1 forecast quarters" in capsys.readouterr().out


# A small network, so that the tests run fast.
MLP = {
    "hidden_layer_sizes": [8],
    "max_iter": 30,
    "seeds": [0, 1, 2, 3],
    "price_transform": "asinh",
    "n_jobs": 1,
}


def test_mlp_gives_the_same_forecast_for_the_same_input_and_seeds():
    train, forecast = linear_data(20, seed=0), linear_data(1, seed=1)
    first = mlp_forecast(train, forecast, LINEAR_COLUMNS, MLP)
    second = mlp_forecast(train, forecast, LINEAR_COLUMNS, MLP)
    np.testing.assert_array_equal(first, second)


def test_mlp_forecast_does_not_depend_on_the_number_of_parallel_fits():
    train, forecast = linear_data(20, seed=0), linear_data(1, seed=1)
    one = mlp_forecast(train, forecast, LINEAR_COLUMNS, MLP)
    four = mlp_forecast(train, forecast, LINEAR_COLUMNS, {**MLP, "n_jobs": 4})
    np.testing.assert_array_equal(one, four)


def test_mlp_is_fitted_on_the_training_rows_only():
    train, forecast = linear_data(20, seed=0), linear_data(1, seed=1)
    alone = mlp_forecast(train, forecast, LINEAR_COLUMNS, MLP)
    # An extreme extra forecast row must not change the other forecasts.
    extreme = forecast.iloc[[0]].assign(load_d2_mw=1e6, price_eur_mwh=1e6)
    together = mlp_forecast(train, pd.concat([forecast, extreme]), LINEAR_COLUMNS, MLP)
    np.testing.assert_array_equal(together[:96], alone)


def test_mlp_leaves_out_rows_with_missing_inputs(capsys):
    train, forecast = linear_data(20, seed=0), linear_data(1, seed=1)
    train.loc[5, "load_d2_mw"] = np.nan
    forecast.loc[7, "price_eur_mwh"] = np.nan
    result = mlp_forecast(train, forecast, LINEAR_COLUMNS, MLP)
    assert np.isnan(result[7])
    assert not np.isnan(np.delete(result, 7)).any()
    assert "1 training quarters and 1 forecast quarters" in capsys.readouterr().out


def test_combine_stages_rescales_the_shares_and_keeps_the_energy_of_a_100_quarter_day():
    # 26 October 2025 has 100 quarters. Shares twice too large still give the
    # day's mean load of 30 MW, so its energy is 0.25 h × 100 × 30 MW.
    market_days = pd.Series(pd.Timestamp("2025-10-26"), index=range(100))
    shape = np.where(np.arange(100) < 50, 1.5, 0.5)
    day_mean = pd.Series([30.0], index=[pd.Timestamp("2025-10-26")])
    load = combine_stages(day_mean, 2 * shape, market_days)
    assert np.allclose(load, 30 * shape)
    assert np.isclose(0.25 * load.sum(), 750.0)


def test_complete_days_allow_a_few_missing_quarters_of_92_96_or_100():
    days = {"2025-01-10": 92, "2025-01-11": 91, "2025-10-26": 96, "2025-10-27": 95}
    train = pd.DataFrame(
        {"market_day": [pd.Timestamp(d) for d, n in days.items() for _ in range(n)]}
    )
    # Missing: 4 of 96, 5 of 96, 4 of 100 and 1 of 96 quarters.
    assert (
        list(complete_days(train, 4))
        == pd.to_datetime(["2025-01-10", "2025-10-26", "2025-10-27"]).tolist()
    )


def two_stage_days(start: str, days: int) -> pd.DataFrame:
    """Quarters of `days` market days with calendar columns, and a load of
    75 MW from 01:00 to 13:00 Finnish time and 25 MW after it: a daily mean
    of 50 MW with a fixed shape."""
    quarters = forecast_quarters(list(pd.date_range(start, periods=days)), 1, 12)
    local = quarters["timestamp"].dt.tz_convert("Europe/Helsinki")
    frame = quarters.assign(
        hour=local.dt.hour,
        minute=local.dt.minute,
        weekday=local.dt.day_of_week,
        holiday=0,
    )
    return frame.assign(actual_mw=np.where(frame["hour"].between(1, 12), 75.0, 25.0))


def test_two_stage_forecast_reproduces_a_known_daily_mean_and_shape():
    train = two_stage_days("2025-01-01", 40)
    forecast = two_stage_days("2025-02-15", 2)
    columns = ["hour", "minute", "weekday", "holiday"]
    settings = {
        "energy_model": "lightgbm",
        "max_missing_quarters": 4,
        "min_day_mean_mw": 10,
    }
    load = two_stage_forecast(
        train, forecast, columns, columns, settings, LIGHTGBM, "asinh"
    )
    assert np.allclose(load, forecast["actual_mw"], atol=0.5)
    assert np.allclose(pd.Series(load).groupby(forecast["market_day"]).mean(), 50.0)
