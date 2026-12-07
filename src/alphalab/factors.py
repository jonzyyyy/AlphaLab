"""Factor definitions.

Every factor implements `compute(prices, as_of)` and may only use data known
up to and including `as_of` — this is what keeps the backtest point-in-time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Factor(ABC):
    """A cross-sectional scoring rule evaluated at a single date."""

    name: str
    higher_is_better: bool

    @abstractmethod
    def compute(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        """Return one score per ticker using only data up to `as_of`."""


class Momentum(Factor):
    """Trailing price return over a fixed lookback window (default ~6 months)."""

    higher_is_better = True

    def __init__(self, lookback_days: int = 126):
        self.lookback_days = lookback_days
        self.name = f"momentum_{lookback_days}d"

    def compute(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        window = prices.loc[:as_of]
        if len(window) <= self.lookback_days:
            return pd.Series(np.nan, index=prices.columns, name=self.name)
        current = window.iloc[-1]
        past = window.iloc[-1 - self.lookback_days]
        return (current / past - 1).rename(self.name)


class Value(Factor):
    """Trailing P/E: price as of `as_of` over the TTM EPS known at `as_of`.

    Both sides are point-in-time: EPS is the latest trailing-12-month figure
    from a filing made strictly before `as_of` (see `load_eps_history`).
    Tickers with zero or negative earnings, or whose latest known figure is
    over `max_staleness_days` old (missed filings, data gaps), get NaN so
    they are excluded from the value ranking rather than scored on a
    meaningless or outdated ratio.
    """

    name = "trailing_pe"
    higher_is_better = False

    def __init__(self, eps_history: pd.DataFrame, max_staleness_days: int = 200):
        # Sorted so the last row per ticker is its most recent period. One filing
        # reports several periods (a 10-K restates prior years), so sorting by
        # filing date alone would leave the pick among them arbitrary.
        self.eps_history = eps_history.dropna(subset=["Filed", "TTM_EPS"]).sort_values(
            ["PeriodEnd", "Filed"], kind="stable"
        )
        self.max_staleness = pd.Timedelta(days=max_staleness_days)

    def eps_as_of(self, as_of: pd.Timestamp) -> pd.Series:
        """TTM EPS for each ticker's most recent period, from filings made before `as_of`."""
        known = self.eps_history[self.eps_history["Filed"] < as_of]
        latest = known.groupby("Ticker").last()
        fresh = latest[as_of - latest["PeriodEnd"] <= self.max_staleness]
        return fresh["TTM_EPS"].where(fresh["TTM_EPS"] > 0)

    def compute(self, prices: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
        last_price = prices.loc[:as_of].iloc[-1]
        eps = self.eps_as_of(as_of).reindex(prices.columns)
        return (last_price / eps).rename(self.name)


def compute_factor_table(
    prices: pd.DataFrame, as_of: pd.Timestamp, factors: list[Factor]
) -> pd.DataFrame:
    """Evaluate all factors at one date; rows are tickers, columns are factors.

    Tickers where every factor is NaN (e.g. no price history yet) are dropped.
    """
    table = pd.concat([f.compute(prices, as_of) for f in factors], axis=1)
    return table.dropna(how="all")
