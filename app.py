"""Streamlit dashboard for the AlphaLab value + momentum strategy.

Run locally with:  streamlit run app.py
All strategy logic lives in the `alphalab` package; this file is UI only.
"""

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from alphalab import (
    Momentum,
    PeriodRun,
    Settings,
    Value,
    backtest_windows,
    build_universe,
    combined_growth,
    cost_summary,
    evaluate_period,
    format_diagnostics,
    format_metrics_table,
    holdings_frame,
    load_eps_history,
    load_market_caps,
    load_membership,
    load_prices,
    members_between,
    universe_tickers,
)

st.set_page_config(page_title="AlphaLab", page_icon="📈", layout="wide")

st.title("AlphaLab — Value + Momentum Factor Strategy")
st.caption(
    "Ranks the largest S&P 500 members at each rebalance on trailing P/E and 6-month momentum, "
    "holds the top composite picks equal-weight, rebalances quarterly, and "
    "compares the result against SPY."
)
st.info(
    "**How to use the train/test split.** The history is split in two. Tune the settings "
    "while looking only at the **train** period (in-sample). Once you've settled on them, look "
    "at the **test** period (out-of-sample): it shows how those choices do on data they weren't "
    "tuned on. If you keep changing settings to improve the test result, the test period "
    "becomes training data too and stops being an honest check. Use *Hide test period* in "
    "the sidebar while you tune."
)

# Sliders start at the defaults in config.py, so the app opens on the same
# run as `python -m alphalab`. Moving a slider changes only this session.
defaults = Settings()


def clamp(value, low, high):
    """Keep a config default inside the slider's range."""
    return min(max(value, low), high)


with st.sidebar:
    st.header("Parameters")
    st.caption("Defaults come from `config.py`.")
    universe_size = st.slider(
        "Universe size (largest by market cap)", 10, 500,
        clamp(defaults.universe_size, 10, 500), step=10,
    )
    top_n = st.slider("Stocks held", 1, 30, clamp(defaults.top_n_stocks, 1, 30))
    data_years = st.slider(
        "Years of history", 1, 15, clamp(defaults.data_years, 1, 15),
        help="SEC EDGAR earnings data starts around 2009, so 15 years is the useful maximum.",
    )
    split_ratio = st.slider(
        "Train fraction", 0.5, 0.9, clamp(defaults.split_ratio, 0.5, 0.9), step=0.05
    )
    cost_bps = st.slider(
        "Trading cost (bps of amount traded)", 0, 100,
        int(clamp(defaults.cost_bps, 0, 100)), step=5,
        help="Bid-ask spread plus market impact. ~5-10 bps is typical for large US stocks.",
    )
    starting_amount = st.number_input(
        "Starting amount ($)", min_value=1_000, value=int(defaults.starting_amount), step=1_000
    )
    st.divider()
    hide_test = st.toggle(
        "Hide test period",
        help="Show only the train period, so you can tune without seeing the test result.",
    )
    restart_at_test = st.toggle(
        "Restart the growth chart at the test start",
        help="Start both lines again at the starting amount when the test period begins, "
        "so the test comparison isn't affected by how far apart they ended the train period.",
    )
    log_scale = st.toggle("Log scale on the growth chart", value=True)
    refresh = st.checkbox(
        "Force re-download",
        help="Ignore the on-disk price/EPS caches for this run.",
    )


@st.cache_data(show_spinner="Loading index membership…")
def cached_membership(refresh: bool) -> pd.DataFrame:
    return load_membership(refresh=refresh)


@st.cache_data(show_spinner="Loading market caps…")
def cached_market_caps(tickers: tuple[str, ...], refresh: bool) -> pd.Series:
    return load_market_caps(list(tickers), refresh=refresh)


@st.cache_data(show_spinner="Downloading prices…")
def cached_prices(tickers: tuple[str, ...], start: date, end: date, refresh: bool):
    return load_prices(list(tickers), start, end, refresh=refresh)


@st.cache_data(show_spinner="Loading EPS history…")
def cached_eps_history(tickers: tuple[str, ...], refresh: bool) -> pd.DataFrame:
    return load_eps_history(list(tickers), refresh=refresh)


if top_n > universe_size:
    st.error(f"Stocks held ({top_n}) can't be more than the universe size ({universe_size}).")
    st.stop()

settings = Settings(
    universe_size=universe_size,
    top_n_stocks=top_n,
    data_years=data_years,
    split_ratio=split_ratio,
    cost_bps=float(cost_bps),
    starting_amount=float(starting_amount),
    refresh=refresh,
)


@st.cache_data(show_spinner="Backtesting the train and test periods…", max_entries=50)
def backtest_periods(settings: Settings, end: date) -> dict[str, PeriodRun]:
    """Both periods' backtests for one combination of settings.

    Cached on everything that changes the results, so display-only controls
    (hide test, restart, log scale, the factor picker) just redraw. The
    starting amount is only a display multiplier, so it's left out of the key.
    Raises ValueError (train period too short) or RuntimeError (data that
    can't be downloaded).
    """
    start = end - timedelta(days=settings.data_years * 365)
    membership = cached_membership(settings.refresh)
    candidates = tuple(members_between(membership, start, end))
    market_caps = cached_market_caps(candidates, settings.refresh)
    prices = cached_prices(tuple(market_caps.index), start, end, settings.refresh)
    dates = pd.DatetimeIndex(prices.index)
    windows = dict(zip(("train", "test"), backtest_windows(dates, settings), strict=True))
    universe = build_universe(settings, membership, market_caps, prices, start, end)

    needed = set().union(
        *(universe_tickers(universe, dates, w, settings.rebalance_freq) for w in windows.values())
    )
    eps = cached_eps_history(tuple(sorted(needed)), settings.refresh)
    factors = [Value(eps), Momentum(settings.momentum_lookback_days)]
    benchmark_prices = cached_prices(
        (settings.benchmark_ticker,), start, end, settings.refresh
    )[settings.benchmark_ticker]
    return {
        name: evaluate_period(
            name, prices, factors, universe, window, benchmark_prices, settings
        )
        for name, window in windows.items()
    }


try:
    periods = backtest_periods(replace(settings, starting_amount=0.0), date.today())
except ValueError as exc:
    st.error(str(exc))
    st.stop()
except RuntimeError as exc:
    # Settings beyond the saved data need SEC EDGAR, which needs SEC_USER_AGENT
    # (set as a secret when deployed). Explain instead of showing a traceback.
    st.warning(
        "These settings need data that isn't saved with the app, and it couldn't be "
        f"downloaded: {exc}\n\nTry settings closer to the defaults."
    )
    st.stop()
shown = ["train"] if hide_test else ["train", "test"]
LABELS = {"train": "Train (in-sample)", "test": "Test (out-of-sample)"}
benchmark = settings.benchmark_ticker

# --- Headline metrics, one row per period ---------------------------------
for name in shown:
    period = periods[name]
    strategy, bench = period.metrics["Strategy"], period.metrics[benchmark]
    st.subheader(f"{LABELS[name]}: {period.index[0].date()} to {period.index[-1].date()}")
    cols = st.columns(4)
    cols[0].metric(
        "Total return",
        f"{strategy['total_return']:.1%}",
        f"{strategy['total_return'] - bench['total_return']:+.1%} vs {benchmark}",
    )
    cols[1].metric(
        "Annualized return",
        f"{strategy['annualized_return']:.1%}",
        f"{strategy['annualized_return'] - bench['annualized_return']:+.1%} vs {benchmark}",
    )
    cols[2].metric(
        "Annualized volatility",
        f"{strategy['annualized_vol']:.1%}",
        f"{strategy['annualized_vol'] - bench['annualized_vol']:+.1%} vs {benchmark}",
        delta_color="inverse",
    )
    cols[3].metric(
        "Sharpe ratio",
        f"{strategy['sharpe_ratio']:.2f}",
        f"{strategy['sharpe_ratio'] - bench['sharpe_ratio']:+.2f} vs {benchmark}",
    )
    st.caption(cost_summary(period, settings))
if hide_test:
    st.caption("Test period hidden. Turn off *Hide test period* in the sidebar to see it.")


def shade_test_period(fig: go.Figure) -> None:
    """Shade the test period on a date-axis chart and label both periods."""
    if hide_test:
        return
    test_index = periods["test"].index
    fig.add_vrect(
        x0=test_index[0], x1=test_index[-1], fillcolor="gray", opacity=0.12,
        line_width=0, layer="below",
        annotation_text="Test (out-of-sample)", annotation_position="top left",
    )
    train_index = periods["train"].index
    fig.add_vrect(
        x0=train_index[0], x1=train_index[-1], fillcolor="gray", opacity=0,
        line_width=0, annotation_text="Train (in-sample)", annotation_position="top left",
    )


# --- Growth chart across both periods ---------------------------------------
COLORS = {"Strategy": "#2f7fe0", "Benchmark": "#f0a030"}  # distinct in light and dark themes


def growth_frame(period: PeriodRun) -> pd.DataFrame:
    return pd.DataFrame(
        {"Strategy": period.result.cum_returns, "Benchmark": period.benchmark_cum_returns}
    )


if hide_test:
    segments = [growth_frame(periods["train"])]
    subtitle = ""
elif restart_at_test:
    # Two separate segments so the line breaks at the restart instead of jumping
    segments = [growth_frame(periods["train"]), growth_frame(periods["test"])]
    subtitle = " (both lines restart at the test start)"
else:
    segments = [combined_growth(periods["train"], periods["test"])]
    subtitle = " (one account carried from train into test)"

fig = go.Figure()
for i, segment in enumerate(segments):
    for column, label in (("Strategy", "Strategy"), ("Benchmark", benchmark)):
        fig.add_scatter(
            x=segment.index,
            y=segment[column] * settings.starting_amount,
            name=label,
            legendgroup=label,
            showlegend=i == 0,
            line=dict(color=COLORS[column]),
            hovertemplate="$%{y:,.0f}",
        )
shade_test_period(fig)
fig.update_layout(
    title=f"Growth of ${settings.starting_amount:,.0f}{subtitle}",
    hovermode="x unified",  # one tooltip with every line's value at that date
    yaxis=dict(title="Portfolio value ($)", type="log" if log_scale else "linear"),
    legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    margin=dict(t=80),
)
st.plotly_chart(fig, width="stretch")
if not hide_test and not restart_at_test:
    st.caption(
        "The percentages above are per period; this chart is one account over both. A "
        "strategy that beats the benchmark in the test period can still end below it if it "
        "started the test period behind."
    )
if log_scale:
    st.caption("Log scale: the same percentage move is the same height in both periods.")

# --- Holdings and full metrics per period ----------------------------------
tabs = st.tabs([LABELS[name] for name in shown])
for tab, name in zip(tabs, shown, strict=True):
    with tab:
        left, right = st.columns(2)
        with left:
            st.markdown("**Holdings per rebalance**")
            st.dataframe(holdings_frame(periods[name].result), width="stretch")
        with right:
            st.markdown("**Metrics**")
            st.dataframe(format_metrics_table(periods[name].metrics), width="stretch")

# --- Factor diagnostics -------------------------------------------------------
st.subheader("Factor diagnostics")
st.caption(
    "The backtest only buys the top few stocks, so its return depends heavily on a handful "
    "of picks. These use **every** candidate at each rebalance to check whether each "
    "score actually orders stocks by what they return next. **IC** (information coefficient) "
    "is the rank correlation between score and the next holding period's return: "
    "0 = no relation, 0.05+ per period is a useful factor, and a t-stat above ~2 means the "
    "average is unlikely to be luck. **Deciles** split the candidates into 10 groups by score; "
    "a working factor's returns rise from decile 1 (worst score) to 10 (best). P/E is flipped "
    "so a higher score is always better; *composite* is the combined rank the strategy "
    "selects on."
)
summary = pd.concat(
    {LABELS[name]: format_diagnostics(periods[name].diagnostics)[0] for name in shown},
    names=["Period", "Factor"],
)
st.dataframe(summary, width="stretch")

left, right = st.columns(2)
with left:
    factor_names = list(periods["train"].diagnostics.ic.columns)
    chosen = st.selectbox(
        "Factor", factor_names, index=factor_names.index("composite"), key="decile_factor"
    )
    decile_fig = go.Figure()
    for name in shown:
        deciles = periods[name].diagnostics.mean_bucket_returns[chosen]
        decile_fig.add_bar(
            x=deciles.index, y=deciles, name=LABELS[name], hovertemplate="%{y:+.2%}"
        )
    decile_fig.update_layout(
        title=f"{chosen}: average return per holding period, by score decile",
        hovermode="x unified",
        xaxis=dict(title="Decile (1 = worst score, 10 = best)", dtick=1),
        yaxis=dict(title="Return", tickformat=".1%"),
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
        margin=dict(t=80),
    )
    st.plotly_chart(decile_fig, width="stretch")
with right:
    ic = pd.concat([periods[name].diagnostics.ic for name in shown])
    ic_fig = go.Figure()
    for factor in ic.columns:
        ic_fig.add_bar(x=ic.index, y=ic[factor], name=factor, hovertemplate="%{y:+.3f}")
    shade_test_period(ic_fig)
    ic_fig.update_layout(
        title="IC at each rebalance",
        hovermode="x unified",
        yaxis=dict(title="Rank correlation with next-period return"),
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
        margin=dict(t=80),
    )
    st.plotly_chart(ic_fig, width="stretch")

st.caption(
    "Known limitations: market caps are estimated for multi-class companies, "
    "acquired companies with no remaining price history are missing, "
    "quarterly TTM EPS is approximate, costs are a flat rate per trade. "
    "See the README for details."
)
