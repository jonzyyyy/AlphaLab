"""Project paths and run settings.

Everything configurable lives in the `Settings` dataclass so the CLI, the
research notebook, and the Streamlit app all run the exact same pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# src/alphalab/config.py -> repo root, independent of the current working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
PRICE_CACHE_DIR = DATA_DIR / "cache"
MARKET_CAP_CACHE = DATA_DIR / "sp500_market_caps.csv"
MEMBERSHIP_CACHE = DATA_DIR / "sp500_membership.csv"
EPS_HISTORY_CACHE = DATA_DIR / "eps_history.csv"
SHARES_HISTORY_CACHE = DATA_DIR / "shares_history.csv"


@dataclass(frozen=True)
class Settings:
    """Parameters for a single research run."""

    data_years: int = 10  # how far back to pull price history, from today
    split_ratio: float = 0.7  # fraction of the date range used as train vs. test
    top_n_stocks: int = 5  # portfolio size: how many stocks are held at once
    universe_size: int = 300  # candidate pool: top N S&P 500 members by market cap on each date
    benchmark_ticker: str = "SPY"  # what the strategy's test-period return is compared against
    starting_amount: float = 10_000.0  # notional portfolio value for the growth chart
    rebalance_freq: str = "QS"  # pandas offset alias for rebalance cadence ("QS" = quarter start)
    cost_bps: float = 10.0  # trading cost in basis points of the amount traded (spread + impact)
    momentum_lookback_days: int = 126  # trading days back for the momentum factor (~6 months)
    risk_free_rate: float = 0.0  # annual rate subtracted from returns when computing Sharpe
    trading_days_per_year: int = 252  # annualization factor for return/volatility metrics
    refresh: bool = False  # True re-downloads everything instead of using the on-disk caches

    def __post_init__(self) -> None:
        if not 0 < self.split_ratio < 1:
            raise ValueError(f"split_ratio must be in (0, 1), got {self.split_ratio}")
        if self.top_n_stocks < 1:
            raise ValueError("top_n_stocks must be at least 1")
        if self.cost_bps < 0:
            raise ValueError("cost_bps can't be negative")
        if self.universe_size < self.top_n_stocks:
            raise ValueError("universe_size must be at least top_n_stocks")
