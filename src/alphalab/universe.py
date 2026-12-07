"""Point-in-time investable universe.

At each rebalance the candidates are the companies that were S&P 500 members
*on that date*, ranked by their market cap *on that date*. Using today's
index list and today's market caps instead would quietly exclude companies
that later shrank or left the index (survivorship bias) and include ones
that only became large later.

Market cap on a date = close that day x shares outstanding from the latest
SEC filing made before it. Closes are split-adjusted (not dividend-adjusted),
so reported share counts are multiplied by any splits after their filing to
match. Companies without usable SEC share counts (multi-class companies such
as Alphabet or Visa, which report a count per class) fall back to an
estimate: today's market cap x close then / close now, which ignores
buybacks and share issuance since then.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def splits_after(
    splits: pd.DataFrame, tickers: pd.Series, dates: pd.Series
) -> np.ndarray:
    """Product of each ticker's splits strictly after each date (1.0 if none).

    `splits` is date x ticker with the split ratio on split days and 0
    otherwise. Vectorized: one reverse cumulative product per ticker, then a
    lookup for each (ticker, date) pair.
    """
    ratios = splits.sort_index().where(splits > 0, 1.0).fillna(1.0).to_numpy(dtype=float)
    # suffix[i, j] = product of ticker j's ratios on rows i and later; the extra
    # final row (1.0) is for dates after the last split row.
    suffix = np.vstack(
        [np.cumprod(ratios[::-1], axis=0)[::-1], np.ones((1, ratios.shape[1]))]
    )
    rows = splits.sort_index().index.searchsorted(pd.DatetimeIndex(dates), side="right")
    cols = splits.columns.get_indexer(pd.Index(tickers))
    factors = np.ones(len(rows))
    known = cols >= 0  # tickers without price data have no split record
    factors[known] = suffix[rows[known], cols[known]]
    return factors


class PointInTimeUniverse:
    """Callable: `universe(as_of)` -> the `size` largest members on `as_of`."""

    def __init__(
        self,
        membership: pd.DataFrame,
        market_caps: pd.Series,
        closes: pd.DataFrame,
        size: int,
        shares_history: pd.DataFrame | None = None,
        splits: pd.DataFrame | None = None,
        max_staleness_days: int = 200,
        max_mismatch: float = 0.25,
    ):
        """
        membership: Ticker/Start/End rows (`load_membership`).
        market_caps: today's market cap per ticker (`load_market_caps`).
        closes, splits: split-adjusted closes and split events
            (`load_closes_and_splits`).
        shares_history: Ticker/AsOf/Filed/Shares rows (`load_shares_history`).
        max_staleness_days: ignore share counts dated longer ago than this.
        max_mismatch: a ticker whose SEC-based market cap today differs from
            Yahoo's by more than this fraction (e.g. a filer reporting one
            share class only) uses the estimate instead.
        """
        tradable = membership["Ticker"].isin(market_caps.index) & membership["Ticker"].isin(
            closes.columns
        )
        self.membership = membership[tradable]
        self.market_caps = market_caps
        self.closes = closes
        self.latest_closes = closes.ffill().iloc[-1]
        self.size = size
        self.max_staleness = pd.Timedelta(days=max_staleness_days)
        self.shares = self._split_adjusted_shares(shares_history, splits)
        self._drop_mismatched_shares(max_mismatch)

    def _split_adjusted_shares(
        self, shares_history: pd.DataFrame | None, splits: pd.DataFrame | None
    ) -> pd.DataFrame:
        """Reported share counts restated on today's (split-adjusted) basis."""
        if shares_history is None:
            return pd.DataFrame(columns=["Ticker", "AsOf", "Filed", "Shares"])
        shares = shares_history.dropna(subset=["Filed", "Shares"]).copy()
        if splits is not None and not shares.empty:
            shares["Shares"] *= splits_after(splits, shares["Ticker"], shares["AsOf"])
        # Last row per ticker = the most recent count (a filing can report several)
        return shares.sort_values(["AsOf", "Filed"], kind="stable")

    def _drop_mismatched_shares(self, max_mismatch: float) -> None:
        latest = self.shares.groupby("Ticker").last()
        if latest.empty:
            return
        tickers = latest.index.intersection(self.market_caps.index).intersection(
            self.latest_closes.index
        )
        sec_cap = latest.loc[tickers, "Shares"] * self.latest_closes[tickers]
        ratio = (sec_cap / self.market_caps[tickers]).where(lambda r: r > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mismatch = np.abs(np.log(ratio)) > np.log(1 + max_mismatch)
        bad = ratio[mismatch | ratio.isna()].index
        if len(bad):
            logger.info(
                "Estimating market cap for %d tickers whose SEC share count doesn't "
                "match Yahoo's market cap: %s", len(bad), ", ".join(sorted(bad)),
            )
        self.shares = self.shares[~self.shares["Ticker"].isin(bad)]

    def members_on(self, as_of: pd.Timestamp) -> list[str]:
        """Index members on `as_of` that we have prices and a market cap for."""
        m = self.membership
        active = (m["Start"] <= as_of) & (m["End"].isna() | (m["End"] > as_of))
        return sorted(set(m.loc[active, "Ticker"]))

    def shares_as_of(self, as_of: pd.Timestamp) -> pd.Series:
        """Most recent split-adjusted share count per ticker, from filings before `as_of`."""
        known = self.shares[self.shares["Filed"] < as_of]
        latest = known.groupby("Ticker").last()
        fresh = latest[as_of - latest["AsOf"] <= self.max_staleness]
        return fresh["Shares"]

    def market_caps_as_of(self, as_of: pd.Timestamp) -> pd.DataFrame:
        """Market cap per member on `as_of` and where it came from.

        Columns: MarketCap, Source ("sec" = SEC share count x close,
        "estimate" = today's market cap scaled by the price change).
        """
        members = self.members_on(as_of)
        close_then = self.closes.loc[:as_of, members].iloc[-1]
        estimate = self.market_caps[members] * close_then / self.latest_closes[members]
        sec = (self.shares_as_of(as_of).reindex(members) * close_then).dropna()
        caps = pd.DataFrame({"MarketCap": estimate, "Source": "estimate"})
        caps.loc[sec.index, "MarketCap"] = sec
        caps.loc[sec.index, "Source"] = "sec"
        return caps.dropna(subset=["MarketCap"]).sort_values("MarketCap", ascending=False)

    def estimated_market_caps(self, as_of: pd.Timestamp) -> pd.Series:
        return self.market_caps_as_of(as_of)["MarketCap"]

    def __call__(self, as_of: pd.Timestamp) -> list[str]:
        return self.estimated_market_caps(as_of).head(self.size).index.tolist()
