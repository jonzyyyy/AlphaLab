"""Data access layer: ticker universe, point-in-time EPS, and price history.

Design goals for running on a laptop:
- The default path never makes per-ticker network calls. The universe and
  EPS-history snapshots are read from committed CSVs, and prices come from a single
  batch `yf.download` that is cached to parquet on disk.
- Expensive refreshes (hundreds of yfinance `.info` / SEC EDGAR requests)
  only happen when `refresh=True` is passed explicitly.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import date

import pandas as pd
import yfinance as yf

from alphalab import edgar
from alphalab.config import (
    EPS_HISTORY_CACHE,
    MARKET_CAP_CACHE,
    PRICE_CACHE_DIR,
)

logger = logging.getLogger(__name__)


def load_universe(refresh: bool = False) -> pd.DataFrame:
    """Return the S&P 500 universe sorted by market cap (largest first).

    Columns: Ticker, MarketCap, CompanyName. Reads the committed snapshot by
    default; `refresh=True` rebuilds it from yfinance (one `.info` request
    per ticker, ~500 requests, several minutes).
    """
    if not refresh and MARKET_CAP_CACHE.exists():
        return pd.read_csv(MARKET_CAP_CACHE)
    if not refresh:
        raise FileNotFoundError(
            f"Universe snapshot not found at {MARKET_CAP_CACHE}. "
            "Run with refresh=True (CLI: --refresh) to rebuild it — note this "
            "makes one yfinance request per S&P 500 ticker."
        )

    from pytickersymbols import PyTickerSymbols

    tickers = sorted(set(PyTickerSymbols().get_sp_500_nyc_yahoo_tickers()))
    logger.warning("Rebuilding universe snapshot: ~%d yfinance .info requests", len(tickers))

    rows = []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
        except Exception as exc:  # yfinance raises a mix of network/JSON errors
            logger.warning("Skipping %s: %s", ticker, exc)
            continue
        market_cap = info.get("marketCap")
        if market_cap:
            price = info.get("regularMarketPrice") or info.get("previousClose") or 0
            rows.append(
                {
                    "Ticker": ticker,
                    "MarketCap": market_cap,
                    "CompanyName": info.get("longName", ticker),
                    "DollarVolume": (info.get("averageVolume") or 0) * price,
                }
            )

    # Dual share classes (GOOG/GOOGL, FOX/FOXA, NWS/NWSA) share a CompanyName;
    # keep the most liquid class by sorting on dollar volume before deduping.
    universe = (
        pd.DataFrame(rows)
        .sort_values("DollarVolume", ascending=False)
        .drop_duplicates(subset="CompanyName")
        .drop(columns="DollarVolume")
        .sort_values("MarketCap", ascending=False)
        .reset_index(drop=True)
    )
    MARKET_CAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(MARKET_CAP_CACHE, index=False)
    return universe


def load_eps_history(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Return point-in-time trailing-12-month EPS from SEC filings.

    Columns: Ticker, PeriodEnd, Filed, TTM_EPS — one row per filing, so the
    Value factor can use only the EPS that had been filed before each
    rebalance date. Read from a committed CSV snapshot; tickers missing from
    it (or all of them, with refresh=True) are fetched from SEC EDGAR, which
    needs the SEC_USER_AGENT environment variable (see `alphalab.edgar`).
    """
    columns = ["Ticker", "PeriodEnd", "Filed", "TTM_EPS"]
    if EPS_HISTORY_CACHE.exists():
        cached = pd.read_csv(EPS_HISTORY_CACHE, parse_dates=["PeriodEnd", "Filed"])
    else:
        cached = pd.DataFrame(columns=columns)

    missing = tickers if refresh else sorted(set(tickers) - set(cached["Ticker"]))
    if missing:
        agent = edgar.user_agent()
        if agent is None:
            message = (
                f"{len(missing)} tickers need EPS from SEC EDGAR, which requires the "
                f"{edgar.USER_AGENT_ENV} environment variable, e.g. "
                f'export {edgar.USER_AGENT_ENV}="Your Name you@example.com"'
            )
            if refresh and not (set(tickers) - set(cached["Ticker"])):
                logger.warning("%s. Using the cached EPS history instead.", message)
                missing = []
            else:
                raise RuntimeError(message)
    if missing:
        logger.info("Fetching EPS history from SEC EDGAR for %d tickers", len(missing))
        fetched = edgar.fetch_ttm_history(missing, agent)
        parts = [f for f in (cached[~cached["Ticker"].isin(missing)], fetched) if not f.empty]
        cached = (
            pd.concat(parts, ignore_index=True) if parts else fetched
        ).sort_values(["Ticker", "PeriodEnd"])
        EPS_HISTORY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(EPS_HISTORY_CACHE, index=False, date_format="%Y-%m-%d")

    return cached[cached["Ticker"].isin(tickers)].reset_index(drop=True)


def load_prices(
    tickers: list[str], start: date, end: date, refresh: bool = False
) -> pd.DataFrame:
    """Return daily close prices (auto-adjusted) as a DataFrame of date x ticker.

    Downloads happen in one batch request and are cached to parquet keyed by
    the ticker set and date range, so repeat runs are fully offline.
    """
    key = hashlib.sha1(",".join(sorted(tickers)).encode()).hexdigest()[:8]
    cache_file = (
        PRICE_CACHE_DIR
        / f"prices_{start:%Y%m%d}_{end:%Y%m%d}_{len(tickers)}t_{key}.parquet"
    )
    if not refresh and cache_file.exists():
        return pd.read_parquet(cache_file)

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(raw.columns, pd.MultiIndex):
        close = close.rename(columns={"Close": tickers[0]})
    close = close.dropna(axis=1, how="all").sort_index()
    if close.empty:
        raise RuntimeError(
            f"No price data returned for {len(tickers)} tickers between {start} and {end}"
        )

    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    close.to_parquet(cache_file)
    return close


def load_benchmark(ticker: str, start: date, end: date, refresh: bool = False) -> pd.Series:
    """Return the benchmark's daily close prices as a Series."""
    prices = load_prices([ticker], start, end, refresh=refresh)
    return prices[ticker]


def train_test_split_index(
    index: pd.DatetimeIndex, split_ratio: float
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Split a date index into train/test segments by position."""
    split_at = int(len(index) * split_ratio)
    if split_at == 0 or split_at == len(index):
        raise ValueError(
            f"split_ratio={split_ratio} leaves an empty train or test set "
            f"for {len(index)} rows"
        )
    return index[:split_at], index[split_at:]
