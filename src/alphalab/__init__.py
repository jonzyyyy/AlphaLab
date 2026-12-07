"""AlphaLab: factor-based equity strategy research."""

from alphalab.backtest import (
    BacktestResult,
    annual_turnover,
    apply_costs,
    break_even_cost_bps,
    hold_equal_weight,
    holding_window,
    period_ends,
    rebalance_schedule,
    run_backtest,
    signal_date,
    turnover,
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
from alphalab.diagnostics import (
    FactorDiagnostics,
    bucket_returns,
    factor_diagnostics,
    format_diagnostics,
    forward_returns,
    information_coefficient,
    oriented_scores,
)
from alphalab.factors import Factor, Momentum, Value, compute_factor_table
from alphalab.metrics import compute_metrics, format_metrics_table, metrics_table
from alphalab.pipeline import (
    PeriodRun,
    backtest_windows,
    build_universe,
    combined_growth,
    cost_summary,
    evaluate_period,
    holdings_frame,
    run_pipeline,
)
from alphalab.plotting import plot_cumulative_returns
from alphalab.selection import composite_rank, select_stocks
from alphalab.universe import PointInTimeUniverse

__version__ = "0.1.0"

__all__ = [
    "BacktestResult",
    "Factor",
    "FactorDiagnostics",
    "Momentum",
    "PeriodRun",
    "PointInTimeUniverse",
    "Settings",
    "Value",
    "annual_turnover",
    "apply_costs",
    "backtest_windows",
    "break_even_cost_bps",
    "bucket_returns",
    "build_universe",
    "combined_growth",
    "compute_factor_table",
    "composite_rank",
    "compute_metrics",
    "cost_summary",
    "evaluate_period",
    "factor_diagnostics",
    "format_diagnostics",
    "format_metrics_table",
    "forward_returns",
    "hold_equal_weight",
    "holding_window",
    "holdings_frame",
    "information_coefficient",
    "load_benchmark",
    "load_closes_and_splits",
    "load_eps_history",
    "load_market_caps",
    "load_membership",
    "load_prices",
    "load_shares_history",
    "members_between",
    "metrics_table",
    "oriented_scores",
    "period_ends",
    "plot_cumulative_returns",
    "rebalance_schedule",
    "run_backtest",
    "run_pipeline",
    "select_stocks",
    "signal_date",
    "turnover",
    "train_test_split_index",
    "universe_tickers",
]
