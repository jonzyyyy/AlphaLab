"""Streamlit dashboard for the AlphaLab value + momentum strategy.

Run locally with:  streamlit run app.py
All strategy logic lives in the `alphalab` package; this file is UI only.
"""

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from alphalab import (
    Momentum,
    Settings,
    Value,
    annual_turnover,
    break_even_cost_bps,
    build_universe,
    cost_summary,
    format_metrics_table,
    holdings_frame,
    load_eps_history,
    load_market_caps,
    load_membership,
    load_prices,
    members_between,
    metrics_table,
    run_backtest,
    train_test_split_index,
    universe_tickers,
)

st.set_page_config(page_title="AlphaLab", page_icon="📈", layout="wide")

st.title("AlphaLab — Value + Momentum Factor Strategy")
st.caption(
    "Ranks the largest S&P 500 members at each rebalance on trailing P/E and 6-month momentum, "
    "holds the top composite picks equal-weight, rebalances quarterly, and "
    "compares the out-of-sample result against SPY."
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
end = date.today()
start = end - timedelta(days=settings.data_years * 365)

membership = cached_membership(settings.refresh)
candidates = tuple(members_between(membership, start, end))
market_caps = cached_market_caps(candidates, settings.refresh)
prices = cached_prices(tuple(market_caps.index), start, end, settings.refresh)
dates = pd.DatetimeIndex(prices.index)
train_index, test_index = train_test_split_index(dates, settings.split_ratio)
universe = build_universe(settings, membership, market_caps, prices, start, end)

needed = universe_tickers(universe, dates, test_index, settings.rebalance_freq)
eps = cached_eps_history(tuple(needed), settings.refresh)
factors = [Value(eps), Momentum(settings.momentum_lookback_days)]

result = run_backtest(
    prices,
    factors,
    settings.top_n_stocks,
    test_index,
    settings.rebalance_freq,
    universe=universe,
    cost_bps=settings.cost_bps,
)
benchmark_prices = cached_prices(
    (settings.benchmark_ticker,), start, end, settings.refresh
)[settings.benchmark_ticker]
benchmark_returns = (
    benchmark_prices.pct_change().reindex(result.daily_returns.index).dropna()
)
benchmark_cum = (1 + benchmark_returns).cumprod()

metrics = metrics_table(
    {"Strategy": result.daily_returns, settings.benchmark_ticker: benchmark_returns},
    trading_days_per_year=settings.trading_days_per_year,
)

st.subheader(
    f"Out-of-sample test: {test_index[0].date()} to {test_index[-1].date()}"
)

strategy = metrics["Strategy"]
benchmark = metrics[settings.benchmark_ticker]
cols = st.columns(4)
cols[0].metric(
    "Total return",
    f"{strategy['total_return']:.1%}",
    f"{strategy['total_return'] - benchmark['total_return']:.1%} vs SPY",
)
cols[1].metric("Annualized return", f"{strategy['annualized_return']:.1%}")
cols[2].metric("Annualized volatility", f"{strategy['annualized_vol']:.1%}")
cols[3].metric("Sharpe ratio", f"{strategy['sharpe_ratio']:.2f}")
st.caption(
    cost_summary(
        {
            "settings": settings,
            "result": result,
            "annual_turnover": annual_turnover(result, settings.trading_days_per_year),
            "break_even_cost_bps": break_even_cost_bps(result, benchmark_returns),
        }
    )
)

fig = go.Figure()
fig.add_scatter(
    x=result.cum_returns.index,
    y=result.cum_returns * settings.starting_amount,
    name="Strategy",
)
fig.add_scatter(
    x=benchmark_cum.index,
    y=benchmark_cum * settings.starting_amount,
    name=settings.benchmark_ticker,
)
fig.update_layout(
    title=f"Growth of ${settings.starting_amount:,.0f}",
    yaxis_title="Portfolio value ($)",
    legend=dict(orientation="h", y=1.02, yanchor="bottom"),
    margin=dict(t=80),
)
st.plotly_chart(fig, width="stretch")

left, right = st.columns(2)
with left:
    st.subheader("Holdings per rebalance")
    st.dataframe(holdings_frame(result), width="stretch")
with right:
    st.subheader("Metrics")
    st.dataframe(format_metrics_table(metrics), width="stretch")

st.caption(
    "Known limitations: market caps are estimated for multi-class companies, "
    "acquired companies with no remaining price history are missing, "
    "quarterly TTM EPS is approximate, costs are a flat rate per trade. "
    "See the README for details."
)
