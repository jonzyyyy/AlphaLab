"""End-to-end research pipeline shared by the CLI, notebook, and Streamlit app."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from alphalab.backtest import (
    BacktestResult,
    annual_turnover,
    break_even_cost_bps,
    run_backtest,
    universe_tickers,
)
from alphalab.config import Settings
from alphalab.data import (
    load_benchmark,
    load_closes_and_splits,
    load_eps_history,
    load_market_caps,
    load_membership,
    load_prices,
    load_shares_history,
    members_between,
    train_test_split_index,
)
from alphalab.factors import Momentum, Value
from alphalab.metrics import metrics_table
from alphalab.universe import PointInTimeUniverse

logger = logging.getLogger(__name__)


def run_pipeline(settings: Settings | None = None) -> dict:
    """Run membership -> prices -> universe -> factors -> backtest -> benchmark.

    Returns a dict with the backtest result, benchmark returns, the metrics
    comparison table, and the intermediate data for inspection.
    """
    settings = settings or Settings()
    end = date.today()
    start = end - timedelta(days=settings.data_years * 365)

    # Everyone who was in the index at any point in the window, including
    # companies that have since left it, so the universe can be rebuilt as
    # it stood on each rebalance date.
    membership = load_membership(refresh=settings.refresh)
    candidates = members_between(membership, start, end)
    market_caps = load_market_caps(candidates, refresh=settings.refresh)

    prices = load_prices(list(market_caps.index), start, end, refresh=settings.refresh)
    universe = build_universe(settings, membership, market_caps, prices, start, end)
    dates = pd.DatetimeIndex(prices.index)
    train_index, test_index = train_test_split_index(dates, settings.split_ratio)
    logger.info(
        "Train %s to %s, test %s to %s",
        train_index[0].date(), train_index[-1].date(),
        test_index[0].date(), test_index[-1].date(),
    )

    needed = universe_tickers(universe, dates, test_index, settings.rebalance_freq)
    eps = load_eps_history(needed, refresh=settings.refresh)
    factors = [Value(eps), Momentum(settings.momentum_lookback_days)]

    result: BacktestResult = run_backtest(
        prices,
        factors,
        settings.top_n_stocks,
        test_index,
        settings.rebalance_freq,
        universe=universe,
        cost_bps=settings.cost_bps,
    )

    benchmark_prices = load_benchmark(
        settings.benchmark_ticker, start, end, refresh=settings.refresh
    )
    # Same dates as the strategy so the metrics share a denominator
    benchmark_returns = (
        benchmark_prices.pct_change().reindex(result.daily_returns.index).dropna()
    )

    metrics = metrics_table(
        {"Strategy": result.daily_returns, settings.benchmark_ticker: benchmark_returns},
        trading_days_per_year=settings.trading_days_per_year,
        risk_free_rate=settings.risk_free_rate,
    )

    return {
        "settings": settings,
        "membership": membership,
        "market_caps": market_caps,
        "universe": universe,
        "prices": prices,
        "train_index": train_index,
        "test_index": test_index,
        "factors": factors,
        "result": result,
        "benchmark_returns": benchmark_returns,
        "benchmark_cum_returns": (1 + benchmark_returns).cumprod(),
        "metrics": metrics,
        "annual_turnover": annual_turnover(result, settings.trading_days_per_year),
        "break_even_cost_bps": break_even_cost_bps(result, benchmark_returns),
    }


def build_universe(
    settings: Settings,
    membership: pd.DataFrame,
    market_caps: pd.Series,
    prices: pd.DataFrame,
    start: date,
    end: date,
) -> PointInTimeUniverse:
    """Point-in-time universe with SEC share counts where available."""
    tickers = list(prices.columns)
    closes, splits = load_closes_and_splits(tickers, start, end, refresh=settings.refresh)
    # Share counts are only needed for companies that were members during the
    # test window, when the universe is actually used.
    _, test_index = train_test_split_index(pd.DatetimeIndex(prices.index), settings.split_ratio)
    first_signal = test_index[0] - timedelta(days=7)  # scores use the prior close
    in_test = [t for t in members_between(membership, first_signal, end) if t in set(tickers)]
    shares = load_shares_history(in_test, refresh=settings.refresh)
    return PointInTimeUniverse(
        membership, market_caps, closes, settings.universe_size,
        shares_history=shares, splits=splits,
    )


def cost_summary(output: dict) -> str:
    """One line on trading costs for a `run_pipeline` output."""
    settings, result = output["settings"], output["result"]
    break_even = output["break_even_cost_bps"]
    if break_even == 0:
        verdict = f"doesn't beat {settings.benchmark_ticker} even before costs"
    elif break_even == float("inf"):
        verdict = f"beats {settings.benchmark_ticker} at any realistic cost"
    else:
        verdict = f"break-even vs {settings.benchmark_ticker}: {break_even:.0f} bps per trade"
    return (
        f"Costs: {settings.cost_bps:g} bps per trade, turnover "
        f"{output['annual_turnover']:.1f}x a year, {verdict}. Return before costs: "
        f"{float((1 + result.gross_returns).prod() - 1):.2%}."
    )


def holdings_frame(result: BacktestResult) -> pd.DataFrame:
    """Holdings per rebalance date as a display-friendly DataFrame."""
    return pd.DataFrame(
        {d.date(): pd.Series(tickers) for d, tickers in result.holdings.items()}
    ).T.rename(columns=lambda i: f"#{i + 1}")
