"""Headless entry point: `python -m alphalab`."""

from __future__ import annotations

import argparse
import logging

from alphalab.config import Settings
from alphalab.metrics import format_metrics_table
from alphalab.pipeline import cost_summary, holdings_frame, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m alphalab",
        description="Run the value+momentum backtest against SPY.",
    )
    parser.add_argument(
        "--refresh",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Re-download universe, trailing EPS, and prices "
        "(universe refresh makes ~500 yfinance requests). "
        "Omit to use the default from Settings; use --no-refresh to force caches.",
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

    print("\nHoldings per rebalance date:")
    print(holdings_frame(output["result"]).to_string())
    print("\nPerformance over the test period:")
    print(format_metrics_table(output["metrics"]).to_string())
    print(f"\n{cost_summary(output)}")


if __name__ == "__main__":
    main()
