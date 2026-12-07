"""The backtest must decide each rebalance using only prices before that day."""

import pandas as pd
import pytest

from alphalab.backtest import period_returns, rebalance_schedule, run_backtest, signal_date
from alphalab.factors import Factor, Momentum


def test_signal_date_is_the_previous_trading_day():
    index = pd.bdate_range("2025-01-01", "2025-01-31")
    # Monday 6 Jan -> Friday 3 Jan
    assert signal_date(index, pd.Timestamp("2025-01-06")) == pd.Timestamp("2025-01-03")
    # A rebalance date that falls on a weekend also uses the Friday before
    assert signal_date(index, pd.Timestamp("2025-01-04")) == pd.Timestamp("2025-01-03")


def test_signal_date_is_always_before_the_rebalance_date():
    index = pd.bdate_range("2025-01-01", "2025-03-31")
    for rebalance_date in index[1:]:
        assert signal_date(index, rebalance_date) < rebalance_date


def test_rebalance_schedule_starts_on_the_first_test_day_then_quarter_starts():
    test_index = pd.bdate_range("2025-02-10", "2025-09-30")
    schedule = rebalance_schedule(test_index, "QS")
    assert list(schedule) == [
        pd.Timestamp("2025-02-10"),
        pd.Timestamp("2025-04-01"),
        pd.Timestamp("2025-07-01"),
    ]


def test_period_returns_include_the_first_day_and_weight_equally():
    index = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0], "B": [100.0, 100.0, 90.0]}, index=index)
    returns = period_returns(prices, ["A", "B"], index[1], index[2])
    # Day 1: A +10%, B 0% -> 5%. Day 2: A +10%, B -10% -> 0%.
    assert list(returns.index) == [index[1], index[2]]
    assert returns.tolist() == pytest.approx([0.05, 0.0])


class RecordingFactor(Factor):
    """Scores every ticker equally and records the dates it was asked about."""

    name = "recorder"
    higher_is_better = True

    def __init__(self):
        self.as_of_dates: list[pd.Timestamp] = []

    def compute(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        self.as_of_dates.append(as_of)
        return pd.Series(0.0, index=prices.columns, name=self.name)


def test_factors_are_never_evaluated_on_or_after_the_rebalance_date():
    index = pd.bdate_range("2025-01-01", "2025-12-31")
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=index)
    recorder = RecordingFactor()
    result = run_backtest(prices, [recorder], top_n=1, test_index=index[100:], freq="QS")
    assert len(recorder.as_of_dates) == len(result.holdings)
    for as_of, rebalance_date in zip(recorder.as_of_dates, result.holdings, strict=True):
        assert as_of < rebalance_date


def test_a_jump_on_the_rebalance_day_does_not_influence_selection():
    """B jumps 50% on the rebalance day itself. Before that A had the better
    momentum, so a point-in-time backtest must still pick A."""
    index = pd.bdate_range("2025-01-01", periods=40)
    rebalance_position = 20
    prices = pd.DataFrame(
        {
            "A": [100.0 + day for day in range(40)],  # steady climb
            "B": [100.0] * rebalance_position + [150.0] * (40 - rebalance_position),
        },
        index=index,
    )
    result = run_backtest(
        prices,
        [Momentum(lookback_days=10)],
        top_n=1,
        test_index=index[rebalance_position:],
        freq="QS",
    )
    assert result.holdings[index[rebalance_position]] == ["A"]


def test_the_universe_limits_the_candidates():
    index = pd.bdate_range("2025-01-01", periods=40)
    prices = pd.DataFrame(
        {"A": [100.0 + day for day in range(40)], "B": [100.0 + 2 * day for day in range(40)]},
        index=index,
    )
    result = run_backtest(
        prices,
        [Momentum(lookback_days=10)],
        top_n=1,
        test_index=index[20:],
        freq="QS",
        universe=lambda as_of: ["A"],
    )
    # B has the stronger momentum but is outside the universe
    assert all(held == ["A"] for held in result.holdings.values())
    assert all(candidates == ["A"] for candidates in result.universes.values())
