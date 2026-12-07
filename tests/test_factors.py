"""Factors may only use data known before the date they are evaluated on."""

import numpy as np
import pandas as pd
import pytest

from alphalab.factors import Momentum, Value, compute_factor_table


@pytest.fixture
def eps_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Ticker": ["AAA", "AAA", "LOSS"],
            "PeriodEnd": pd.to_datetime(["2024-12-31", "2025-03-31", "2025-03-31"]),
            "Filed": pd.to_datetime(["2025-02-01", "2025-05-01", "2025-05-01"]),
            "TTM_EPS": [2.0, 3.0, -1.0],
        }
    )


def test_value_ignores_a_filing_made_on_the_evaluation_date(eps_history):
    value = Value(eps_history)
    assert value.eps_as_of(pd.Timestamp("2025-05-01"))["AAA"] == 2.0
    assert value.eps_as_of(pd.Timestamp("2025-05-02"))["AAA"] == 3.0


def test_value_uses_the_latest_period_when_one_filing_reports_several():
    # A 10-K reports the latest year and restates earlier ones; an amendment
    # to an old period filed later must not replace the newer figure either.
    history = pd.DataFrame(
        {
            "Ticker": ["AAA"] * 4,
            "PeriodEnd": pd.to_datetime(["2025-12-31", "2023-12-31", "2024-12-31", "2024-12-31"]),
            "Filed": pd.to_datetime(["2026-02-01", "2026-02-01", "2026-02-01", "2026-03-01"]),
            "TTM_EPS": [5.0, 1.0, 3.0, 3.5],
        }
    )
    assert Value(history).eps_as_of(pd.Timestamp("2026-03-15"))["AAA"] == 5.0


def test_value_has_no_eps_before_the_first_filing(eps_history):
    assert "AAA" not in Value(eps_history).eps_as_of(pd.Timestamp("2025-01-15")).index


def test_value_drops_stale_eps(eps_history):
    value = Value(eps_history, max_staleness_days=200)
    # The latest period ended 2025-03-31; 245 days later it is too old to use
    assert "AAA" not in value.eps_as_of(pd.Timestamp("2025-12-01")).index


def test_value_gives_no_score_for_negative_earnings(eps_history):
    assert np.isnan(Value(eps_history).eps_as_of(pd.Timestamp("2025-06-01"))["LOSS"])


def test_value_is_price_over_eps_at_the_evaluation_date(eps_history):
    index = pd.bdate_range("2025-05-01", periods=5)
    prices = pd.DataFrame({"AAA": [30.0, 33.0, 36.0, 39.0, 42.0]}, index=index)
    pe = Value(eps_history).compute(prices, index[2])
    assert pe["AAA"] == pytest.approx(36.0 / 3.0)


def test_momentum_is_the_return_over_the_lookback():
    index = pd.bdate_range("2025-01-01", periods=5)
    prices = pd.DataFrame({"A": [100.0, 105.0, 110.0, 120.0, 999.0]}, index=index)
    # Evaluated on day 3 with a 2-day lookback: 120 / 105 - 1. Day 4 is unseen.
    score = Momentum(lookback_days=2).compute(prices, index[3])
    assert score["A"] == pytest.approx(120.0 / 105.0 - 1)


def test_momentum_is_nan_without_enough_history():
    index = pd.bdate_range("2025-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, index=index)
    assert Momentum(lookback_days=5).compute(prices, index[-1]).isna().all()


def test_factor_table_drops_tickers_with_no_scores(eps_history):
    index = pd.bdate_range("2025-05-01", periods=5)
    prices = pd.DataFrame(
        {"AAA": [30.0, 31.0, 32.0, 33.0, 34.0], "NEW": [np.nan] * 4 + [10.0]}, index=index
    )
    table = compute_factor_table(prices, index[3], [Value(eps_history), Momentum(2)])
    assert list(table.index) == ["AAA"]
