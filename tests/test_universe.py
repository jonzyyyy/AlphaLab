"""The universe on each date uses only members and market caps as of that date."""

import numpy as np
import pandas as pd
import pytest

from alphalab.universe import PointInTimeUniverse, splits_after

DATES = pd.bdate_range("2025-01-01", "2025-12-31")


@pytest.fixture
def universe() -> PointInTimeUniverse:
    membership = pd.DataFrame(
        {
            "Ticker": ["AAA", "JOINER", "LEAVER", "NOPRICE"],
            "Start": pd.to_datetime(["2020-01-01", "2025-06-02", "2020-01-01", "2020-01-01"]),
            "End": pd.to_datetime([None, None, "2025-03-03", None]),
        }
    )
    # Today's market caps (what Yahoo reports now)
    market_caps = pd.Series({"AAA": 100.0, "JOINER": 50.0, "LEAVER": 30.0, "NOPRICE": 999.0})
    closes = pd.DataFrame({"AAA": 10.0, "JOINER": 10.0, "LEAVER": 10.0}, index=DATES)
    # AAA had a 2-for-1 split on 2 Jun; closes are already split-adjusted
    splits = pd.DataFrame(0.0, index=DATES, columns=closes.columns)
    splits.loc["2025-06-02", "AAA"] = 2.0
    shares_history = pd.DataFrame(
        {
            "Ticker": ["AAA", "JOINER"],
            "AsOf": pd.to_datetime(["2025-03-31", "2025-03-31"]),
            "Filed": pd.to_datetime(["2025-04-25", "2025-04-25"]),
            # AAA: 5 pre-split shares = 10 today, x close 10 = 100, matching Yahoo.
            # JOINER: 1 x 10 = 10 vs Yahoo's 50, so it is distrusted.
            "Shares": [5.0, 1.0],
        }
    )
    return PointInTimeUniverse(
        membership, market_caps, closes, size=1, shares_history=shares_history, splits=splits
    )


def test_members_follow_join_and_leave_dates(universe):
    assert universe.members_on(pd.Timestamp("2025-02-03")) == ["AAA", "LEAVER"]
    assert universe.members_on(pd.Timestamp("2025-03-03")) == ["AAA"]  # left that day
    assert universe.members_on(pd.Timestamp("2025-06-02")) == ["AAA", "JOINER"]


def test_members_without_prices_are_excluded(universe):
    assert "NOPRICE" not in universe.members_on(pd.Timestamp("2025-06-02"))


def test_share_counts_are_used_only_after_they_are_filed(universe):
    on_filing_day = universe.market_caps_as_of(pd.Timestamp("2025-04-25"))
    after_filing = universe.market_caps_as_of(pd.Timestamp("2025-04-28"))
    assert on_filing_day.loc["AAA", "Source"] == "estimate"
    assert after_filing.loc["AAA", "Source"] == "sec"


def test_share_counts_are_restated_for_later_splits(universe):
    caps = universe.market_caps_as_of(pd.Timestamp("2025-05-01"))
    assert caps.loc["AAA", "MarketCap"] == pytest.approx(10.0 * 10.0)


def test_share_counts_that_disagree_with_today_fall_back_to_the_estimate(universe):
    caps = universe.market_caps_as_of(pd.Timestamp("2025-07-01"))
    assert caps.loc["JOINER", "Source"] == "estimate"
    assert caps.loc["JOINER", "MarketCap"] == pytest.approx(50.0)  # 50 x 10 / 10


def test_stale_share_counts_fall_back_to_the_estimate(universe):
    caps = universe.market_caps_as_of(pd.Timestamp("2025-12-01"))  # 245 days after 31 Mar
    assert caps.loc["AAA", "Source"] == "estimate"


def test_estimate_scales_todays_market_cap_by_the_price_change():
    membership = pd.DataFrame(
        {"Ticker": ["AAA"], "Start": pd.to_datetime(["2020-01-01"]), "End": [pd.NaT]}
    )
    closes = pd.DataFrame({"AAA": np.linspace(5.0, 10.0, len(DATES))}, index=DATES)
    universe = PointInTimeUniverse(membership, pd.Series({"AAA": 100.0}), closes, size=1)
    # On the first day the price was half of today's, so the estimate is half
    assert universe.estimated_market_caps(DATES[0])["AAA"] == pytest.approx(50.0)


def test_universe_returns_the_largest_members_on_the_date(universe):
    assert universe(pd.Timestamp("2025-07-01")) == ["AAA"]
    universe.size = 5
    assert universe(pd.Timestamp("2025-07-01")) == ["AAA", "JOINER"]


def test_the_most_recent_share_count_wins_when_one_filing_reports_several():
    membership = pd.DataFrame(
        {"Ticker": ["AAA"], "Start": pd.to_datetime(["2020-01-01"]), "End": [pd.NaT]}
    )
    closes = pd.DataFrame({"AAA": 10.0}, index=DATES)
    shares_history = pd.DataFrame(
        {
            "Ticker": ["AAA", "AAA"],
            "AsOf": pd.to_datetime(["2025-03-31", "2024-12-31"]),
            "Filed": pd.to_datetime(["2025-04-25", "2025-04-25"]),
            "Shares": [10.0, 9.0],
        }
    )
    universe = PointInTimeUniverse(
        membership, pd.Series({"AAA": 100.0}), closes, size=1, shares_history=shares_history
    )
    assert universe.shares_as_of(pd.Timestamp("2025-05-01"))["AAA"] == 10.0


def test_splits_after_multiplies_only_splits_later_than_each_date():
    index = pd.bdate_range("2025-01-01", periods=5)
    splits = pd.DataFrame(0.0, index=index, columns=["A", "B"])
    splits.loc[index[1], "A"] = 2.0
    splits.loc[index[3], "A"] = 3.0
    tickers = pd.Series(["A", "A", "A", "A", "B", "NOSPLITDATA"])
    dates = pd.Series([index[0], index[1], index[3], index[4], index[0], index[0]])
    # A split on the count's own date is already reflected in that count
    assert splits_after(splits, tickers, dates).tolist() == [6.0, 3.0, 1.0, 1.0, 1.0, 1.0]
