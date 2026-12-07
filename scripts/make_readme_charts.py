"""Regenerate the charts in the README.

    python scripts/make_readme_charts.py

1. assets/bias_fixes.png: out-of-sample return after each bias fix. The
   figures are fixed history: each was measured on the test window when that
   fix was committed (commits listed below).
2. assets/equity_curve.png: today's run of the default `Settings` against SPY,
   from the cached data (no network needed once the caches exist).
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from alphalab import Settings, run_pipeline  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "assets"

STRATEGY = "#257de0"
BENCHMARK = "#8c8c8c"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

# (label, test-period total return %, commit)
BIAS_FIXES = [
    ("Naive backtest", 108.8, "07268c8"),
    ("Trade at the prior close\n(no one-day look-ahead)", 115.3, "aa02628"),
    ("EPS as filed at the time\n(SEC EDGAR)", 57.5, "6731943"),
    ("Index members and market caps\nas of each date", 8.1, "040a14b"),
    ("Market caps from SEC\nshare counts", 7.3, "bf8904f"),
]
SPY_RETURN = 12.7


def style(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def bias_chart() -> None:
    labels = [label for label, _, _ in BIAS_FIXES][::-1]
    values = [value for _, value, _ in BIAS_FIXES][::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    bars = ax.barh(labels, values, color=STRATEGY, height=0.55)
    ax.axvline(SPY_RETURN, color=BENCHMARK, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(SPY_RETURN + 1.5, -0.62, f"SPY over the same period: {SPY_RETURN:.1f}%",
            color=MUTED, fontsize=9, va="center")
    for bar, value in zip(bars, values, strict=True):
        # Keep labels clear of the SPY line for bars that end near it
        x = max(bar.get_width(), SPY_RETURN) + 2
        ax.text(x, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
                va="center", color=TEXT, fontsize=10)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_ylim(-0.95, len(values) - 0.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.tick_params(axis="y", colors=TEXT, labelsize=9.5)
    ax.set_title("Out-of-sample return as each bias was removed (cumulative, top to bottom)",
                 loc="left", color=TEXT, fontsize=11.5, pad=12)
    fig.tight_layout()
    fig.savefig(ASSETS / "bias_fixes.png", facecolor="white")
    plt.close(fig)


def equity_chart() -> None:
    output = run_pipeline(Settings(refresh=False))  # the defaults in config.py
    settings = output["settings"]
    series = {
        "Strategy": (output["result"].cum_returns, STRATEGY),
        settings.benchmark_ticker: (output["benchmark_cum_returns"], BENCHMARK),
    }
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for name, (cum, color) in series.items():
        growth = cum * settings.starting_amount
        ax.plot(growth.index, growth.to_numpy(), color=color, linewidth=2, label=name)
        ax.annotate(f"{name} {cum.iloc[-1] - 1:+.1%}", (growth.index[-1], growth.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    color=TEXT, fontsize=9.5)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.yaxis.set_major_formatter(lambda y, _: f"${y:,.0f}")
    ax.legend(frameon=False, loc="upper left", labelcolor=TEXT)
    start, end = output["test_index"][0], output["test_index"][-1]
    ax.set_title(
        f"Growth of ${settings.starting_amount:,.0f}, out-of-sample "
        f"({start:%b %Y} to {end:%b %Y})\n{settings.universe_size} largest members, "
        f"{settings.top_n_stocks} held, {settings.cost_bps:g} bps costs",
        loc="left", color=TEXT, fontsize=11.5, pad=12,
    )
    ax.margins(x=0)
    fig.tight_layout()
    fig.subplots_adjust(right=0.82)
    fig.savefig(ASSETS / "equity_curve.png", facecolor="white")
    plt.close(fig)
    print(output["metrics"].loc["total_return"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    ASSETS.mkdir(exist_ok=True)
    bias_chart()
    equity_chart()
