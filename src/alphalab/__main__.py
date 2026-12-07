"""Headless entry point: `python -m alphalab`."""

from __future__ import annotations

import argparse
import logging

from alphalab.config import Settings
from alphalab.diagnostics import format_diagnostics
from alphalab.metrics import format_metrics_table
from alphalab.pipeline import cost_summary, holdings_frame, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m alphalab",
        description="Run the value+momentum backtest against SPY on the train and "
        "test periods.",
    )
    parser.add_argument(
        "--refresh",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Re-download membership, market caps, SEC data and prices instead of "
        "using the on-disk caches (several hundred requests, a few minutes).",
    )
    parser.add_argument("--universe-size", type=int, default=None)
    parser.add_argument("--years", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument(
        "--cost-bps", type=float, default=None,
        help="Trading cost in basis points of the amount traded (default from Settings)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    overrides = {
        key: value
        for key, value in {
            "universe_size": args.universe_size,
            "data_years": args.years,
            "top_n_stocks": args.top_n,
            "cost_bps": args.cost_bps,
            "refresh": args.refresh,  # None unless --refresh/--no-refresh was passed
        }.items()
        if value is not None
    }
    settings = Settings(**overrides)

    output = run_pipeline(settings)

    for name, label in (("train", "TRAIN (in-sample)"), ("test", "TEST (out-of-sample)")):
        period = output[name]
        print(f"\n===== {label}: {period.index[0].date()} to {period.index[-1].date()} =====")
        print("\nHoldings per rebalance date:")
        print(holdings_frame(period.result).to_string())
        print("\nPerformance:")
        print(format_metrics_table(period.metrics).to_string())
        print(f"\n{cost_summary(period, settings)}")

        summary, deciles = format_diagnostics(period.diagnostics)
        print("\nFactor diagnostics across every candidate (IC = rank correlation of")
        print("score with the next holding period's return; higher score = better):")
        print(summary.to_string())
        print("\nAverage return per holding period by score decile (1 = worst, 10 = best):")
        print(deciles.to_string())


if __name__ == "__main__":
    main()
