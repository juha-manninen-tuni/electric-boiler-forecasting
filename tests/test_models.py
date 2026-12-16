"""Tests of the training quarters, on synthetic data."""

import numpy as np
import pandas as pd

from boiler_forecast.models import training_quarters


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
