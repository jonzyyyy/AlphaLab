"""Train and test are backtested separately, over windows that don't overlap."""

import numpy as np
import pandas as pd
import pytest

from alphalab.config import Settings
from alphalab.factors import Momentum
from alphalab.pipeline import backtest_windows, combined_growth, evaluate_period


def test_train_skips_the_momentum_warm_up_and_ends_before_test():
    dates = pd.bdate_range("2020-01-01", periods=1000)
    settings = Settings(split_ratio=0.7, momentum_lookback_days=126)
    train, test = backtest_windows(dates, settings)
    assert train[0] == dates[127]  # the first signal close has 126 days of history
    assert train[-1] == dates[699]
    assert test[0] == dates[700]
    assert test[-1] == dates[-1]


def test_a_train_period_shorter_than_the_warm_up_is_rejected():
    dates = pd.bdate_range("2020-01-01", periods=200)
    with pytest.raises(ValueError, match="warm-up"):
        backtest_windows(dates, Settings(split_ratio=0.5, momentum_lookback_days=126))


@pytest.fixture
def two_periods():
    index = pd.bdate_range("2024-01-01", "2025-12-31")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (len(index), 12)), axis=0),
        index=index,
        columns=[f"T{i}" for i in range(12)],
    )
    benchmark = prices.mean(axis=1)
    settings = Settings(
        top_n_stocks=3, universe_size=10, momentum_lookback_days=20, split_ratio=0.6
    )
    factors = [Momentum(20)]
    train_window, test_window = backtest_windows(index, settings)

    def everyone(as_of):
        return list(prices.columns)

    return {
        name: evaluate_period(name, prices, factors, everyone, window, benchmark, settings)
        for name, window in (("train", train_window), ("test", test_window))
    }


def test_each_period_is_measured_on_its_own_days(two_periods):
    train, test = two_periods["train"], two_periods["test"]
    assert train.index[-1] < test.index[0]
    assert train.benchmark_returns.index.equals(train.index)
    assert test.metrics.loc["n_days", "Strategy"] == len(test.index)
    # Each period starts in cash, so its first trade buys a whole portfolio
    assert test.result.turnover.iloc[0] == pytest.approx(1.0)


def test_growth_carries_the_train_account_into_test(two_periods):
    train, test = two_periods["train"], two_periods["test"]
    growth = combined_growth(train, test)
    end_of_train = train.result.cum_returns.iloc[-1]
    assert growth["Strategy"].loc[train.index[-1]] == pytest.approx(end_of_train)
    assert growth["Strategy"].iloc[-1] == pytest.approx(
        end_of_train * test.result.cum_returns.iloc[-1]
    )
