"""Selection, metrics, and small data helpers."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from alphalab.data import members_between, train_test_split_index
from alphalab.factors import Factor
from alphalab.metrics import compute_metrics, format_metrics_table, metrics_table
from alphalab.selection import select_stocks


class Score(Factor):
    def __init__(self, name: str, higher_is_better: bool):
        self.name = name
        self.higher_is_better = higher_is_better

    def compute(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        raise NotImplementedError


def test_selection_averages_the_factor_ranks():
    factors = [Score("pe", higher_is_better=False), Score("momentum", higher_is_better=True)]
    table = pd.DataFrame(
        {"pe": [10.0, 20.0, 30.0], "momentum": [0.1, 0.3, 0.2]}, index=["A", "B", "C"]
    )
    # Ranks (1 = best): A pe 1 + mom 3 = 2.0, B 2 + 1 = 1.5, C 3 + 2 = 2.5
    assert select_stocks(table, factors, top_n=2) == ["B", "A"]


def test_selection_ranks_missing_scores_last_but_keeps_the_stock():
    factors = [Score("pe", higher_is_better=False), Score("momentum", higher_is_better=True)]
    table = pd.DataFrame(
        {"pe": [np.nan, 20.0, 30.0], "momentum": [0.9, 0.1, 0.0]}, index=["NOEPS", "B", "C"]
    )
    # NOEPS: pe last (3) + mom 1 = 2.0, B 1 + 2 = 1.5, C 2 + 3 = 2.5
    assert select_stocks(table, factors, top_n=3) == ["B", "NOEPS", "C"]


def test_metrics_on_known_returns():
    returns = pd.Series([0.10, -0.10])
    metrics = compute_metrics(returns, trading_days_per_year=252)
    assert metrics["total_return"] == pytest.approx(1.1 * 0.9 - 1)
    assert metrics["annualized_return"] == pytest.approx(0.99 ** (252 / 2) - 1)
    assert metrics["annualized_vol"] == pytest.approx(np.std([0.1, -0.1], ddof=1) * np.sqrt(252))
    assert metrics["n_days"] == 2


def test_metrics_need_at_least_two_days():
    assert np.isnan(compute_metrics(pd.Series([0.01]))["total_return"])


def test_metrics_table_formats_returns_as_percentages():
    table = metrics_table({"Strategy": pd.Series([0.10, 0.0, 0.05])})
    formatted = format_metrics_table(table)
    assert formatted.loc["total_return", "Strategy"] == "15.50%"
    assert formatted.loc["n_days", "Strategy"] == "3"


def test_members_between_includes_anyone_in_the_index_during_the_window():
    membership = pd.DataFrame(
        {
            "Ticker": ["STAYED", "LEFT_EARLY", "LEFT_DURING", "JOINED_LATE"],
            "Start": pd.to_datetime(["2010-01-01", "2010-01-01", "2010-01-01", "2026-01-01"]),
            "End": pd.to_datetime([None, "2019-06-01", "2021-06-01", None]),
        }
    )
    assert members_between(membership, date(2020, 1, 1), date(2025, 1, 1)) == [
        "LEFT_DURING",
        "STAYED",
    ]


def test_train_test_split_keeps_order_and_rejects_empty_sides():
    index = pd.bdate_range("2025-01-01", periods=10)
    train, test = train_test_split_index(index, 0.7)
    assert len(train) == 7 and len(test) == 3 and train[-1] < test[0]
    with pytest.raises(ValueError):
        train_test_split_index(index, 0.01)
