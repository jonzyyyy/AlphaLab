"""End-to-end research pipeline shared by the CLI, notebook, and Streamlit app.

The history is split in two, and the strategy is backtested on each part
separately:

- train (in-sample): the earlier part. Tune settings and choose factors by
  looking at this period only.
- test (out-of-sample): the later part. Run it once the choices are fixed;
  its result estimates how the strategy does on data it wasn't tuned on.

Both periods use the same point-in-time universe, EPS and costs. Each starts
from cash, so the test result doesn't depend on what the train period held.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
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
from alphalab.diagnostics import FactorDiagnostics, factor_diagnostics
from alphalab.factors import Factor, Momentum, Value
from alphalab.metrics import metrics_table
from alphalab.universe import PointInTimeUniverse

PERIODS = ("train", "test")

logger = logging.getLogger(__name__)


@dataclass
class PeriodRun:
    """The backtest of one period (train or test) and everything measured on it."""

    name: str
    result: BacktestResult
    benchmark_returns: pd.Series  # on the same days as the strategy's returns
    metrics: pd.DataFrame  # Strategy vs benchmark (`metrics_table`)
    annual_turnover: float
    break_even_cost_bps: float
    diagnostics: FactorDiagnostics

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.result.daily_returns.index)

    @property
    def benchmark_cum_returns(self) -> pd.Series:
        return (1 + self.benchmark_returns).cumprod()


def backtest_windows(
    dates: pd.DatetimeIndex, settings: Settings
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """The train and test windows to backtest.

    The train window skips its first `momentum_lookback_days` (+1 for the
    signal close): before that, momentum has no history to look back on and
    the strategy would rank on P/E alone.
    """
    train_index, test_index = train_test_split_index(dates, settings.split_ratio)
    warmup = settings.momentum_lookback_days + 1
    if len(train_index) <= warmup:
        raise ValueError(
            f"The train period ({len(train_index)} days) is shorter than the "
            f"{warmup}-day momentum warm-up; use more history or a larger train fraction"
        )
    return train_index[warmup:], test_index


def evaluate_period(
    name: str,
    prices: pd.DataFrame,
    factors: list[Factor],
    universe: Callable[[pd.Timestamp], list[str]],
    window: pd.DatetimeIndex,
    benchmark_prices: pd.Series,
    settings: Settings,
) -> PeriodRun:
    """Backtest one window and measure it against the benchmark."""
    result = run_backtest(
        prices,
        factors,
        settings.top_n_stocks,
        window,
        settings.rebalance_freq,
        universe=universe,
        cost_bps=settings.cost_bps,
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
    return PeriodRun(
        name=name,
        result=result,
        benchmark_returns=benchmark_returns,
        metrics=metrics,
        annual_turnover=annual_turnover(result, settings.trading_days_per_year),
        break_even_cost_bps=break_even_cost_bps(result, benchmark_returns),
        diagnostics=factor_diagnostics(prices, result, factors, window),
    )


def run_pipeline(settings: Settings | None = None) -> dict:
    """Run membership -> prices -> universe -> factors -> backtest -> benchmark.

    Returns a dict with a `PeriodRun` for each of "train" and "test", plus
    the intermediate data for inspection.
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
    windows = dict(zip(PERIODS, backtest_windows(dates, settings), strict=True))
    for name, window in windows.items():
        logger.info("%s: %s to %s", name.title(), window[0].date(), window[-1].date())

    needed = sorted(
        set().union(
            *(
                universe_tickers(universe, dates, window, settings.rebalance_freq)
                for window in windows.values()
            )
        )
    )
    eps = load_eps_history(needed, refresh=settings.refresh)
    factors = [Value(eps), Momentum(settings.momentum_lookback_days)]
    benchmark_prices = load_benchmark(
        settings.benchmark_ticker, start, end, refresh=settings.refresh
    )

    output: dict = {
        "settings": settings,
        "membership": membership,
        "market_caps": market_caps,
        "universe": universe,
        "prices": prices,
        "factors": factors,
        "benchmark_prices": benchmark_prices,
    }
    for name, window in windows.items():
        output[name] = evaluate_period(
            name, prices, factors, universe, window, benchmark_prices, settings
        )
    return output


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
    # Share counts for every company that was a member during the window, so
    # train-period market caps are as accurate as test-period ones.
    members = [t for t in members_between(membership, start, end) if t in set(tickers)]
    shares = load_shares_history(members, refresh=settings.refresh)
    return PointInTimeUniverse(
        membership, market_caps, closes, settings.universe_size,
        shares_history=shares, splits=splits,
    )


def cost_summary(period: PeriodRun, settings: Settings) -> str:
    """One line on trading costs for one period's backtest."""
    break_even = period.break_even_cost_bps
    benchmark = settings.benchmark_ticker
    if break_even == 0:
        verdict = f"doesn't beat {benchmark} even before costs"
    elif break_even == float("inf"):
        verdict = f"beats {benchmark} at any realistic cost"
    else:
        verdict = f"break-even vs {benchmark}: {break_even:.0f} bps per trade"
    gross = float((1 + period.result.gross_returns).prod() - 1)
    return (
        f"Costs: {settings.cost_bps:g} bps per trade, turnover "
        f"{period.annual_turnover:.1f}x a year, {verdict}. Return before costs: {gross:.2%}."
    )


def combined_growth(train: PeriodRun, test: PeriodRun) -> pd.DataFrame:
    """Growth of 1.0 from the start of train through the end of test.

    Columns: Strategy and Benchmark. The test period continues from where
    train ended, so the curve is one continuous account.
    """
    strategy = pd.concat([train.result.daily_returns, test.result.daily_returns])
    benchmark = pd.concat([train.benchmark_returns, test.benchmark_returns])
    return pd.DataFrame(
        {"Strategy": (1 + strategy).cumprod(), "Benchmark": (1 + benchmark).cumprod()}
    )


def holdings_frame(result: BacktestResult) -> pd.DataFrame:
    """Holdings per rebalance date as a display-friendly DataFrame."""
    return pd.DataFrame(
        {d.date(): pd.Series(tickers) for d, tickers in result.holdings.items()}
    ).T.rename(columns=lambda i: f"#{i + 1}")
