"""Point-in-time backtest: rank, hold, rebalance.

At each rebalance date the portfolio is rebuilt from factor scores computed
using only data up to the previous trading day's close, over the universe as
it stood on that day. It is bought equal-weight at that close and then held:
weights drift with prices until the next rebalance, as they would in a real
account. Returns are accumulated strictly within the test window.

Transaction costs: at each rebalance the trade is the move from the drifted
weights to the new equal weights. Turnover = sum of |new - old| weight (2.0
means selling everything and buying a new portfolio), and the cost is
turnover x `cost_bps`, deducted on the first day of the new holding period.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alphalab.factors import Factor, compute_factor_table
from alphalab.selection import select_stocks


@dataclass
class BacktestResult:
    daily_returns: pd.Series  # after transaction costs
    cum_returns: pd.Series  # growth of 1.0 over the test period, after costs
    holdings: dict[pd.Timestamp, list[str]]  # rebalance date -> tickers held
    # rebalance date -> candidate tickers
    universes: dict[pd.Timestamp, list[str]] = field(default_factory=lambda: {})
    gross_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    # first trading day of each holding period -> weight traded to get there
    turnover: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    cost_bps: float = 0.0


def rebalance_schedule(test_index: pd.DatetimeIndex, freq: str = "QS") -> pd.DatetimeIndex:
    """Rebalance dates within the test window, always including its first day."""
    dates = pd.date_range(test_index[0], test_index[-1], freq=freq)
    if len(dates) == 0 or dates[0] != test_index[0]:
        dates = dates.insert(0, test_index[0])
    return dates


def signal_date(index: pd.DatetimeIndex, rebalance_date: pd.Timestamp) -> pd.Timestamp:
    """The last trading day strictly before the period starting on `rebalance_date`.

    Scores use this close: it is the price we'd actually trade at, and the
    period's first return (that close -> next close) must not feed the signal.
    """
    return index[max(int(index.searchsorted(rebalance_date)) - 1, 0)]


@dataclass
class HoldingPeriod:
    returns: pd.Series  # daily portfolio returns over the period, before costs
    start_weights: pd.Series  # equal weights bought at the close before the period
    end_weights: pd.Series  # weights after drifting with prices to the period's end


def hold_equal_weight(
    prices: pd.DataFrame,
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> HoldingPeriod:
    """Buy `tickers` equal-weight at the close before `start` and hold to `end`.

    Weights are not reset each day: a stock that rises becomes a bigger share
    of the portfolio until the next rebalance. Tickers without a price at the
    purchase close can't be bought and are left out. A stock whose prices stop
    (e.g. it was acquired) is held at its last price.
    """
    window = prices.loc[:end, tickers]
    seed_position = max(int(window.index.searchsorted(start)) - 1, 0)
    window = window.iloc[seed_position:].ffill()
    buyable = window.columns[window.iloc[0].notna()] if len(window) else window.columns[:0]
    if len(buyable) == 0:
        empty = pd.Series(dtype=float)
        return HoldingPeriod(empty, empty, empty)

    growth = window[buyable] / window[buyable].iloc[0]  # value of $1 put in each stock
    value = growth.mean(axis=1)  # equal dollars in each at the start
    returns = value.pct_change().iloc[1:]
    returns = returns.loc[returns.index >= start]
    start_weights = pd.Series(1.0 / len(buyable), index=buyable)
    last = growth.iloc[-1]
    return HoldingPeriod(returns, start_weights, last / last.sum())


def turnover(old_weights: pd.Series, new_weights: pd.Series) -> float:
    """Total weight traded to move from `old_weights` to `new_weights`.

    Buying a portfolio from cash is 1.0; replacing every holding is 2.0.
    """
    tickers = old_weights.index.union(new_weights.index)
    old = old_weights.reindex(tickers, fill_value=0.0)
    new = new_weights.reindex(tickers, fill_value=0.0)
    return float((new - old).abs().sum())


def apply_costs(gross_returns: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Deduct turnover x cost from the first day of each holding period.

    `turnover` is indexed by that first day. Trading happens at the previous
    close, so the day's return applies to what is left after paying costs.
    """
    if cost_bps == 0 or turnover.empty:
        return gross_returns
    kept = 1 - turnover.reindex(gross_returns.index, fill_value=0.0) * cost_bps / 10_000
    return (1 + gross_returns) * kept - 1


def annual_turnover(result: BacktestResult, trading_days_per_year: int = 252) -> float:
    """Average weight traded per year (e.g. 6.0 = the portfolio traded 6x over)."""
    years = len(result.gross_returns) / trading_days_per_year
    return float(result.turnover.sum() / years) if years > 0 else np.nan


def break_even_cost_bps(
    result: BacktestResult,
    benchmark_returns: pd.Series,
    max_bps: float = 2_000.0,
) -> float:
    """Cost per trade (bps) at which the strategy's total return falls to the benchmark's.

    0 if it doesn't beat the benchmark even before costs; `inf` if it still
    does at `max_bps`.
    """
    target = float(np.prod(1 + benchmark_returns.to_numpy(dtype=float)))

    def growth(cost: float) -> float:
        net = apply_costs(result.gross_returns, result.turnover, cost)
        return float(np.prod(1 + net.to_numpy(dtype=float)))

    if growth(0.0) <= target:
        return 0.0
    if growth(max_bps) > target:
        return np.inf
    low, high = 0.0, max_bps
    for _ in range(50):  # bisection: growth falls as cost rises
        mid = (low + high) / 2
        low, high = (mid, high) if growth(mid) > target else (low, mid)
    return (low + high) / 2


def run_backtest(
    prices: pd.DataFrame,
    factors: list[Factor],
    top_n: int,
    test_index: pd.DatetimeIndex,
    freq: str = "QS",
    universe: Callable[[pd.Timestamp], list[str]] | None = None,
    cost_bps: float = 0.0,
) -> BacktestResult:
    """Run the quarterly-rebalanced strategy over the test window.

    `universe(date)` returns the candidate tickers on a date (see
    `PointInTimeUniverse`); without it every column of `prices` is a candidate.
    `cost_bps` is the cost of trading, in basis points of the amount traded.
    """
    schedule = rebalance_schedule(test_index, freq)
    holdings: dict[pd.Timestamp, list[str]] = {}
    universes: dict[pd.Timestamp, list[str]] = {}
    all_returns: list[pd.Series] = []
    traded: dict[pd.Timestamp, float] = {}
    weights = pd.Series(dtype=float)  # start in cash

    for i, rebalance_date in enumerate(schedule):
        as_of = signal_date(pd.DatetimeIndex(prices.index), rebalance_date)
        candidates = universe(as_of) if universe is not None else list(prices.columns)
        table = compute_factor_table(prices[candidates], as_of, factors)
        selected = select_stocks(table, factors, top_n)
        holdings[rebalance_date] = selected
        universes[rebalance_date] = candidates

        period_end = (
            schedule[i + 1] - pd.Timedelta(days=1)
            if i + 1 < len(schedule)
            else test_index[-1]
        )
        period = hold_equal_weight(prices, selected, rebalance_date, period_end)
        if not period.returns.empty:
            traded[period.returns.index[0]] = turnover(weights, period.start_weights)
            weights = period.end_weights
            all_returns.append(period.returns)

    parts = [r for r in all_returns if not r.empty]
    gross = pd.concat(parts).reindex(test_index).dropna() if parts else pd.Series(dtype=float)
    turnover_series = pd.Series(traded, dtype=float)
    daily_returns = apply_costs(gross, turnover_series, cost_bps)
    return BacktestResult(
        daily_returns=daily_returns,
        cum_returns=(1 + daily_returns).cumprod(),
        holdings=holdings,
        universes=universes,
        gross_returns=gross,
        turnover=turnover_series,
        cost_bps=cost_bps,
    )


def universe_tickers(
    universe: Callable[[pd.Timestamp], list[str]],
    index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    freq: str = "QS",
) -> list[str]:
    """Every ticker that will be a candidate at some rebalance (e.g. to fetch EPS for)."""
    dates = rebalance_schedule(test_index, freq)
    return sorted(set().union(*(universe(signal_date(index, d)) for d in dates)))
