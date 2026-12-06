"""Data access layer: index membership, market caps, point-in-time EPS, and prices.

Design goals for running on a laptop:
- The default path never makes per-ticker network calls. The membership,
  market-cap, and EPS-history snapshots are read from committed CSVs, and
  prices come from a single batch `yf.download` cached to parquet on disk.
- Expensive refreshes (hundreds of yfinance `.info` / SEC EDGAR requests)
  only happen when `refresh=True` is passed explicitly.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from alphalab import edgar
from alphalab.config import (
    EPS_HISTORY_CACHE,
    MARKET_CAP_CACHE,
    MEMBERSHIP_CACHE,
    PRICE_CACHE_DIR,
    SHARES_HISTORY_CACHE,
)

logger = logging.getLogger(__name__)


MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"
)
# Symbol changes where Yahoo files the company's whole price history under the
# new ticker, so the old one has no prices. Acquired/delisted companies are
# not renames and stay as they are (they simply have no prices).
RENAMED_TICKERS = {"BK": "BNY", "FI": "FISV", "MMC": "MRSH"}


def load_membership(refresh: bool = False) -> pd.DataFrame:
    """Historical S&P 500 membership: one row per stint in the index.

    Columns: Ticker (Yahoo format), Start, End (NaT = still a member; a
    ticker is a member on dates Start <= d < End). Source: the MIT-licensed
    fja05680/sp500 dataset, kept as a committed snapshot; `refresh=True`
    re-downloads it.
    """
    if refresh or not MEMBERSHIP_CACHE.exists():
        logger.info("Downloading S&P 500 membership history")
        request = urllib.request.Request(
            MEMBERSHIP_URL, headers={"User-Agent": "AlphaLab research script"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = pd.read_csv(response)
        MEMBERSHIP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(MEMBERSHIP_CACHE, index=False)

    raw = pd.read_csv(MEMBERSHIP_CACHE, parse_dates=["start_date", "end_date"])
    tickers = raw["ticker"].str.replace(".", "-", regex=False).replace(RENAMED_TICKERS)
    return pd.DataFrame({"Ticker": tickers, "Start": raw["start_date"], "End": raw["end_date"]})


def members_between(membership: pd.DataFrame, start: date, end: date) -> list[str]:
    """Every ticker that was an index member at any point in [start, end]."""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    active = (membership["Start"] <= end_ts) & (
        membership["End"].isna() | (membership["End"] > start_ts)
    )
    return sorted(set(membership.loc[active, "Ticker"]))


def load_market_caps(tickers: list[str], refresh: bool = False) -> pd.Series:
    """Current market cap per ticker (largest first), one share class per company.

    Read from a committed snapshot; tickers missing from it (or all of them,
    with refresh=True) are fetched with one yfinance `.info` request each.
    Tickers Yahoo no longer knows (acquired/delisted) are recorded with no
    market cap so they are not re-requested on every run. Dual share classes
    (GOOG/GOOGL, FOX/FOXA, NWS/NWSA) share a CompanyName; the most liquid
    class by dollar volume is kept.
    """
    columns = ["Ticker", "MarketCap", "CompanyName", "DollarVolume"]
    if MARKET_CAP_CACHE.exists():
        cached = pd.read_csv(MARKET_CAP_CACHE).reindex(columns=columns)
    else:
        cached = pd.DataFrame(columns=columns)

    missing = tickers if refresh else sorted(set(tickers) - set(cached["Ticker"]))
    if missing:
        logger.warning("Fetching market caps: %d yfinance .info requests", len(missing))
        rows = []
        for ticker in missing:
            try:
                info = yf.Ticker(ticker).info
            except Exception as exc:  # yfinance raises a mix of network/JSON errors
                if "404" not in str(exc):
                    logger.warning("Skipping %s (will retry next run): %s", ticker, exc)
                    continue
                info = {}
            price = info.get("regularMarketPrice") or info.get("previousClose") or 0
            rows.append(
                {
                    "Ticker": ticker,
                    "MarketCap": info.get("marketCap"),
                    "CompanyName": info.get("longName", ticker),
                    "DollarVolume": (info.get("averageVolume") or 0) * price,
                }
            )
        fetched = pd.DataFrame(rows, columns=columns)
        parts = [f for f in (cached[~cached["Ticker"].isin(missing)], fetched) if not f.empty]
        cached = pd.concat(parts, ignore_index=True) if parts else fetched
        MARKET_CAP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        cached.sort_values("MarketCap", ascending=False).to_csv(MARKET_CAP_CACHE, index=False)

    known = cached[cached["Ticker"].isin(tickers)].dropna(subset=["MarketCap"])
    return (
        known.sort_values("DollarVolume", ascending=False)
        .drop_duplicates(subset="CompanyName")
        .set_index("Ticker")["MarketCap"]
        .sort_values(ascending=False)
    )


def _load_edgar_history(
    cache_file: Path,
    tickers: list[str],
    refresh: bool,
    fetch: Callable[[list[str], str], pd.DataFrame],
    date_columns: list[str],
    what: str,
) -> pd.DataFrame:
    """Shared cache logic for per-filing EDGAR data (EPS, share counts).

    Read from a committed CSV snapshot; tickers missing from it (or all of
    them, with refresh=True) are fetched from SEC EDGAR, which needs the
    SEC_USER_AGENT environment variable (see `alphalab.edgar`).
    """
    if cache_file.exists():
        cached = pd.read_csv(cache_file, parse_dates=date_columns)
    else:
        cached = pd.DataFrame(columns=["Ticker"])

    missing = tickers if refresh else sorted(set(tickers) - set(cached["Ticker"]))
    agent = edgar.user_agent()
    if missing:
        if agent is None:
            message = (
                f"{len(missing)} tickers need {what} from SEC EDGAR, which requires the "
                f"{edgar.USER_AGENT_ENV} environment variable, e.g. "
                f'export {edgar.USER_AGENT_ENV}="Your Name you@example.com"'
            )
            if refresh and not (set(tickers) - set(cached["Ticker"])):
                logger.warning("%s. Using the cached %s instead.", message, what)
                missing = []
            else:
                raise RuntimeError(message)
    if missing and agent is not None:
        logger.info("Fetching %s from SEC EDGAR for %d tickers", what, len(missing))
        fetched = fetch(missing, agent)
        parts = [f for f in (cached[~cached["Ticker"].isin(missing)], fetched) if not f.empty]
        merged = pd.concat(parts, ignore_index=True) if parts else fetched
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        merged.sort_values(["Ticker", date_columns[0]]).to_csv(
            cache_file, index=False, date_format="%Y-%m-%d"
        )
        # Re-read so dtypes match the no-fetch path exactly.
        cached = pd.read_csv(cache_file, parse_dates=date_columns)

    return cached[cached["Ticker"].isin(tickers)].reset_index(drop=True)


def load_eps_history(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Return point-in-time trailing-12-month EPS from SEC filings.

    Columns: Ticker, PeriodEnd, Filed, TTM_EPS — one row per filing, so the
    Value factor can use only the EPS that had been filed before each
    rebalance date.
    """
    return _load_edgar_history(
        EPS_HISTORY_CACHE, tickers, refresh, edgar.fetch_ttm_history,
        ["PeriodEnd", "Filed"], "EPS history",
    )


def load_shares_history(tickers: list[str], refresh: bool = False) -> pd.DataFrame:
    """Return shares outstanding as reported on each SEC filing's cover page.

    Columns: Ticker, AsOf, Filed, Shares (as reported, not split-adjusted).
    Multi-class companies have no rows; their market cap is estimated instead.
    """
    return _load_edgar_history(
        SHARES_HISTORY_CACHE, tickers, refresh, edgar.fetch_shares,
        ["AsOf", "Filed"], "share counts",
    )


def _price_cache_file(kind: str, tickers: list[str], start: date, end: date) -> Path:
    key = hashlib.sha1(",".join(sorted(tickers)).encode()).hexdigest()[:8]
    return PRICE_CACHE_DIR / f"{kind}_{start:%Y%m%d}_{end:%Y%m%d}_{len(tickers)}t_{key}.parquet"


def _download(tickers: list[str], start: date, end: date, **kwargs) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end, progress=False, group_by="column", **kwargs)
    if raw is None:
        raise RuntimeError(f"yfinance returned nothing for {len(tickers)} tickers")
    if not isinstance(raw.columns, pd.MultiIndex):  # single ticker on old yfinance
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers[:1]])
    return raw


def _field(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """One field (e.g. "Close") of a download, as a date x ticker frame."""
    frame = raw[name]
    if not isinstance(frame, pd.DataFrame):
        frame = frame.to_frame()
    return frame


def load_prices(
    tickers: list[str], start: date, end: date, refresh: bool = False
) -> pd.DataFrame:
    """Return daily close prices (auto-adjusted) as a DataFrame of date x ticker.

    Adjusted for splits *and* dividends, so day-to-day changes are total
    returns. Downloads happen in one batch request and are cached to parquet
    keyed by the ticker set and date range, so repeat runs are fully offline.
    """
    cache_file = _price_cache_file("prices", tickers, start, end)
    if not refresh and cache_file.exists():
        return pd.read_parquet(cache_file)

    close = _field(_download(tickers, start, end, auto_adjust=True), "Close")
    close = close.dropna(axis="columns", how="all").sort_index()
    if close.empty:
        raise RuntimeError(
            f"No price data returned for {len(tickers)} tickers between {start} and {end}"
        )

    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    close.to_parquet(cache_file)
    return close


def load_closes_and_splits(
    tickers: list[str], start: date, end: date, refresh: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closes adjusted for splits only (not dividends), plus split events.

    These are what market cap needs: close x shares outstanding. Dividend-
    adjusted prices would understate past market caps by the dividends paid
    since. Split events (date x ticker, ratio, 0 = none) are used to put
    reported share counts on the same basis as the split-adjusted closes.
    """
    close_file = _price_cache_file("closes", tickers, start, end)
    splits_file = _price_cache_file("splits", tickers, start, end)
    if not refresh and close_file.exists() and splits_file.exists():
        return pd.read_parquet(close_file), pd.read_parquet(splits_file)

    raw = _download(tickers, start, end, auto_adjust=False, actions=True)
    close = _field(raw, "Close").dropna(axis="columns", how="all").sort_index()
    splits = _field(raw, "Stock Splits").reindex(columns=close.columns).fillna(0).sort_index()

    PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    close.to_parquet(close_file)
    splits.to_parquet(splits_file)
    return close, splits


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
