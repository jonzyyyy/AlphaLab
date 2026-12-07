"""Rebuilding point-in-time EPS and share counts from SEC filings (no network)."""

import pandas as pd
import pytest

from alphalab import edgar


def fact(start: str, end: str, val: float, filed: str) -> dict:
    return {
        "start": pd.Timestamp(start),
        "end": pd.Timestamp(end),
        "val": val,
        "filed": pd.Timestamp(filed),
    }


@pytest.fixture
def eps_facts() -> pd.DataFrame:
    return pd.DataFrame(
        [
            fact("2024-01-01", "2024-12-31", 4.0, "2025-02-15"),  # FY2024 (10-K)
            fact("2024-01-01", "2024-03-31", 1.0, "2024-05-01"),  # Q1 2024 YTD
            fact("2024-01-01", "2024-06-30", 2.0, "2024-08-01"),  # H1 2024 YTD
            fact("2025-01-01", "2025-03-31", 1.5, "2025-05-01"),  # Q1 2025 YTD
            fact("2025-04-01", "2025-06-30", 1.6, "2025-08-01"),  # Q2 2025, quarter only
            fact("2025-01-01", "2025-06-30", 3.1, "2025-08-01"),  # H1 2025 YTD
            # FY2024 restated in the next year's 10-K: must be ignored
            fact("2024-01-01", "2024-12-31", 3.8, "2026-02-15"),
        ]
    )


def test_ttm_from_10k_and_10q_filings(eps_facts):
    ttm = edgar.ttm_history(eps_facts).set_index("PeriodEnd")
    # 10-K: the full-year figure as first reported (not the 3.8 restatement)
    assert ttm.loc["2024-12-31", "TTM_EPS"] == pytest.approx(4.0)
    # 10-Q: prior full year + this year's YTD - last year's YTD
    assert ttm.loc["2025-03-31", "TTM_EPS"] == pytest.approx(4.0 + 1.5 - 1.0)
    assert ttm.loc["2025-06-30", "TTM_EPS"] == pytest.approx(4.0 + 3.1 - 2.0)


def test_ttm_is_dated_by_its_latest_filing(eps_facts):
    ttm = edgar.ttm_history(eps_facts).set_index("PeriodEnd")
    assert ttm.loc["2025-03-31", "Filed"] == pd.Timestamp("2025-05-01")
    assert ttm.loc["2024-12-31", "Filed"] == pd.Timestamp("2025-02-15")


def test_ttm_skips_quarters_without_a_prior_full_year(eps_facts):
    ttm = edgar.ttm_history(eps_facts)
    assert pd.Timestamp("2024-03-31") not in set(ttm["PeriodEnd"])


def test_ttm_of_no_facts_is_empty():
    empty = pd.DataFrame(columns=["start", "end", "val", "filed"])
    assert list(edgar.ttm_history(empty).columns) == ["PeriodEnd", "Filed", "TTM_EPS"]
    assert edgar.ttm_history(empty).empty


def test_split_adjust_divides_only_by_later_splits():
    facts = pd.DataFrame(
        [
            fact("2024-01-01", "2024-03-31", 10.0, "2024-05-01"),  # before the split
            fact("2024-04-01", "2024-06-30", 1.0, "2024-08-01"),  # after the split
        ]
    )
    splits = pd.Series(
        [10.0], index=pd.DatetimeIndex(["2024-06-10"]).tz_localize("America/New_York")
    )
    adjusted = edgar.split_adjust(facts, splits)
    assert adjusted["val"].tolist() == pytest.approx([1.0, 1.0])


def shares_fact(end: str, val: float, filed: str, form: str = "10-Q") -> dict:
    return {"end": end, "val": val, "filed": filed, "form": form}


def test_shares_history_keeps_first_filed_counts_and_drops_per_class_ones(monkeypatch):
    facts = [
        shares_fact("2025-04-20", 1000, "2025-05-01"),
        shares_fact("2025-04-20", 1010, "2025-06-01", "10-Q/A"),  # amendment: ignored
        shares_fact("2025-07-20", 500, "2025-08-01"),  # two classes on one cover page:
        shares_fact("2025-07-20", 300, "2025-08-01"),  # can't attribute, so dropped
        shares_fact("2025-09-01", 999, "2025-09-05", "8-K"),  # not a periodic report
    ]
    monkeypatch.setattr(edgar, "_get_json", lambda url, agent: {"units": {"shares": facts}})
    history = edgar.fetch_shares_history(123, "agent")
    assert history.to_dict("records") == [
        {"AsOf": pd.Timestamp("2025-04-20"), "Filed": pd.Timestamp("2025-05-01"), "Shares": 1000.0}
    ]


def test_failed_fetches_are_left_out_so_they_are_retried(monkeypatch):
    monkeypatch.setattr(edgar, "fetch_cik_map", lambda agent: {"OK": 1, "EMPTY": 2, "DOWN": 3})

    def build(ticker: str, cik: int) -> pd.DataFrame:
        if ticker == "OK":
            return pd.DataFrame({"Value": [1.0]})
        if ticker == "EMPTY":
            return pd.DataFrame(columns=["Value"])
        raise ConnectionError("SEC unavailable")

    tickers = ["OK", "EMPTY", "DOWN", "NOCIK"]
    result = edgar._fetch_per_ticker(tickers, "agent", build, ["Value"], "x")
    # Tickers with no data get a placeholder row so they aren't re-fetched;
    # a ticker whose fetch failed gets no row, so the next run tries again.
    assert result["Ticker"].tolist() == ["OK", "EMPTY", "NOCIK"]
    assert result.set_index("Ticker")["Value"].isna().tolist() == [False, True, True]
