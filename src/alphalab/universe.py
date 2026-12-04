"""Point-in-time investable universe.

At each rebalance the candidates are the companies that were S&P 500 members
*on that date*, ranked by their market cap *on that date*. Using today's
index list and today's market caps instead would quietly exclude companies
that later shrank or left the index (survivorship bias) and include ones
that only became large later.

Historical market cap is estimated as today's market cap scaled by the price
move since then: cap_then ~= cap_now * price_then / price_now. Prices are
split-adjusted, so splits cancel out; buybacks and share issuance do not
(they shift a company's estimate by a few percent a year), which is accurate
enough for ranking companies into or out of a top-N cutoff.
"""

from __future__ import annotations

import pandas as pd


class PointInTimeUniverse:
    """Callable: `universe(as_of)` -> the `size` largest members on `as_of`."""

    def __init__(
        self,
        membership: pd.DataFrame,
        market_caps: pd.Series,
        prices: pd.DataFrame,
        size: int,
    ):
        tradable = membership["Ticker"].isin(market_caps.index) & membership["Ticker"].isin(
            prices.columns
        )
        self.membership = membership[tradable]
        self.market_caps = market_caps
        self.prices = prices
        self.latest_prices = prices.ffill().iloc[-1]
        self.size = size

    def members_on(self, as_of: pd.Timestamp) -> list[str]:
        """Index members on `as_of` that we have prices and a market cap for."""
        m = self.membership
        active = (m["Start"] <= as_of) & (m["End"].isna() | (m["End"] > as_of))
        return sorted(set(m.loc[active, "Ticker"]))

    def estimated_market_caps(self, as_of: pd.Timestamp) -> pd.Series:
        members = self.members_on(as_of)
        price_then = self.prices.loc[:as_of, members].iloc[-1]
        estimate = self.market_caps[members] * price_then / self.latest_prices[members]
        return estimate.dropna().sort_values(ascending=False)

    def __call__(self, as_of: pd.Timestamp) -> list[str]:
        return self.estimated_market_caps(as_of).head(self.size).index.tolist()
