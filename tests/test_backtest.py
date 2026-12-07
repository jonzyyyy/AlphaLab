"""The backtest must decide each rebalance using only prices before that day."""

import pandas as pd
import pytest

from alphalab.backtest import (
    apply_costs,
    break_even_cost_bps,
    hold_equal_weight,
    rebalance_schedule,
    run_backtest,
    signal_date,
    turnover,
)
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


def test_holdings_are_bought_equal_weight_then_drift_with_prices():
    index = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 200.0, 300.0], "B": [100.0] * 3}, index=index)
    period = hold_equal_weight(prices, ["A", "B"], index[1], index[2])
    # $0.50 in each: A goes 0.5 -> 1.0 -> 1.5, B stays 0.5. Portfolio 1 -> 1.5 -> 2.
    assert list(period.returns.index) == [index[1], index[2]]
    assert period.returns.tolist() == pytest.approx([0.5, 2.0 / 1.5 - 1])
    assert period.start_weights.to_dict() == {"A": 0.5, "B": 0.5}
    assert period.end_weights.to_dict() == pytest.approx({"A": 0.75, "B": 0.25})


def test_stocks_without_a_price_at_purchase_are_not_bought():
    index = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0], "NEW": [None, 50.0, 60.0]}, index=index)
    period = hold_equal_weight(prices, ["A", "NEW"], index[1], index[2])
    assert period.start_weights.to_dict() == {"A": 1.0}
    assert period.returns.tolist() == pytest.approx([0.10, 0.10])


def test_turnover_counts_both_sells_and_buys():
    equal = pd.Series({"A": 0.5, "B": 0.5})
    assert turnover(pd.Series(dtype=float), equal) == pytest.approx(1.0)  # buy from cash
    assert turnover(equal, pd.Series({"C": 0.5, "D": 0.5})) == pytest.approx(2.0)  # replace all
    assert turnover(equal, equal) == pytest.approx(0.0)
    # Same stocks after drifting to 75/25: trim A by 0.25 and add 0.25 to B
    assert turnover(pd.Series({"A": 0.75, "B": 0.25}), equal) == pytest.approx(0.5)


def test_costs_are_charged_on_the_first_day_of_each_period():
    index = pd.bdate_range("2025-01-01", periods=3)
    gross = pd.Series([0.01, 0.02, 0.03], index=index)
    traded = pd.Series({index[0]: 1.0, index[2]: 2.0})
    net = apply_costs(gross, traded, cost_bps=10)
    assert net.tolist() == pytest.approx([1.01 * (1 - 0.001) - 1, 0.02, 1.03 * (1 - 0.002) - 1])
    assert apply_costs(gross, traded, cost_bps=0).equals(gross)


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


def two_quarter_backtest(cost_bps: float):
    """A and B swap places in momentum each quarter, so the holding changes."""
    index = pd.bdate_range("2025-01-01", "2025-06-30")
    first_half = index < pd.Timestamp("2025-03-15")
    a = [100 + (i if up else 60 - i * 0.5) for i, up in enumerate(first_half)]
    b = [100 + (0 if up else i) for i, up in enumerate(first_half)]
    prices = pd.DataFrame({"A": a, "B": b}, index=index)
    return run_backtest(
        prices, [Momentum(lookback_days=10)], top_n=1,
        test_index=index[20:], freq="QS", cost_bps=cost_bps,
    )


def test_zero_cost_matches_gross_returns():
    result = two_quarter_backtest(cost_bps=0)
    assert result.daily_returns.equals(result.gross_returns)


def test_switching_holdings_costs_twice_the_rate():
    result = two_quarter_backtest(cost_bps=25)
    assert [held for held in result.holdings.values()] == [["A"], ["B"]]
    # Buy A from cash (1.0), then sell all of A and buy B (2.0)
    assert result.turnover.tolist() == pytest.approx([1.0, 2.0])
    first_day = result.turnover.index[1]
    expected = (1 + result.gross_returns[first_day]) * (1 - 2.0 * 0.0025) - 1
    assert result.daily_returns[first_day] == pytest.approx(expected)


def test_break_even_cost_brings_the_return_down_to_the_benchmark():
    result = two_quarter_backtest(cost_bps=0)
    gross_growth = (1 + result.gross_returns).prod()
    benchmark = pd.Series(0.0, index=result.gross_returns.index)
    benchmark.iloc[0] = gross_growth * 0.99 - 1  # benchmark ends 1% below the strategy
    cost = break_even_cost_bps(result, benchmark)
    net = apply_costs(result.gross_returns, result.turnover, cost)
    assert 0 < cost < 2_000
    assert (1 + net).prod() == pytest.approx((1 + benchmark).prod(), rel=1e-6)
    # A benchmark the strategy can't beat even before costs gives 0
    assert break_even_cost_bps(result, benchmark * 0 + 0.05) == 0.0
