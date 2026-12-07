"""Point-in-time trailing EPS and share counts from SEC EDGAR XBRL filings.

Each 10-Q/10-K reports diluted EPS for the quarter, the fiscal year-to-date,
and (in a 10-K) the full year, together with the date the filing was made.
From those facts we rebuild trailing-twelve-month (TTM) EPS as it was known on
each filing date:

    10-K:  TTM = full-year EPS
    10-Q:  TTM = prior full year + current YTD - prior-year YTD

Only the *originally filed* value of each period is used (later restatements
are ignored), and each fact is divided by any stock splits that happened after
it was filed so it is on the same share basis as yfinance's split-adjusted
prices. EPS is not strictly additive across periods (share counts change), so
the 10-Q arithmetic is a close approximation, not an exact figure.

Shares outstanding come from each 10-Q/10-K cover page
(dei:EntityCommonStockSharesOutstanding), dated by filing, and are stored as
reported; `PointInTimeUniverse` puts them on today's share basis using the
split events from the price download.

The SEC requires a User-Agent that identifies the requester, e.g.
"Jane Doe jane@example.com". It is read from the SEC_USER_AGENT environment
variable so it never ends up in the repository.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

USER_AGENT_ENV = "SEC_USER_AGENT"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
SHARES_URL = (
    "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/"
    "EntityCommonStockSharesOutstanding.json"
)
PERIODIC_FORMS = ["10-Q", "10-K", "10-Q/A", "10-K/A"]
# Tried in order; most filers use the first, a few only report a combined/basic figure.
EPS_TAGS = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasicAndDiluted",
    "EarningsPerShareBasic",
)
REQUEST_PAUSE_SECONDS = 0.12  # SEC fair-access limit is 10 requests/second

# When a company reorganizes under a new holding company, the SEC ticker map
# points at the new registrant, but the filing history stays with the old one.
# Map new CIK -> earlier CIKs whose facts should be merged in.
PREDECESSOR_CIKS: dict[int, tuple[int, ...]] = {
    2115436: (34088,),  # ExxonMobil Holdings Corp (2026) <- Exxon Mobil Corp
}

ANNUAL_DAYS = (340, 380)  # 52/53-week fiscal years land anywhere in here
DATE_TOLERANCE = pd.Timedelta(days=10)


def user_agent() -> str | None:
    return os.environ.get(USER_AGENT_ENV) or None


def _get_json(url: str, agent: str, attempts: int = 4) -> dict | None:
    """GET a JSON document; None on 404 (concept not reported by this filer).

    Transient failures (rate limiting, 5xx, dropped connections) are retried
    with backoff, so one blip doesn't leave a ticker cached as "no data".
    """
    request = urllib.request.Request(url, headers={"User-Agent": agent})
    for attempt in range(attempts):
        time.sleep(REQUEST_PAUSE_SECONDS if attempt == 0 else 2**attempt)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code != 429 and exc.code < 500 or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
    return None


def fetch_cik_map(agent: str) -> dict[str, int]:
    """Ticker -> CIK for every SEC registrant, keyed in Yahoo's format (BRK-B)."""
    data = _get_json(TICKER_MAP_URL, agent) or {}
    return {row["ticker"].upper().replace(".", "-"): int(row["cik_str"]) for row in data.values()}


def fetch_eps_facts(cik: int, agent: str) -> pd.DataFrame:
    """All EPS facts for one company (and any predecessor registrants)."""
    frames = [_fetch_registrant_eps(c, agent) for c in (*PREDECESSOR_CIKS.get(cik, ()), cik)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["start", "end", "val", "filed"])
    return pd.concat(frames, ignore_index=True)


def _fetch_registrant_eps(cik: int, agent: str) -> pd.DataFrame:
    """EPS facts filed under one CIK: start, end, val, filed."""
    for tag in EPS_TAGS:
        data = _get_json(CONCEPT_URL.format(cik=cik, tag=tag), agent)
        if data and "USD/shares" in data.get("units", {}):
            facts = pd.DataFrame(data["units"]["USD/shares"])
            facts = facts[facts["form"].isin(PERIODIC_FORMS)]
            for column in ("start", "end", "filed"):
                facts[column] = pd.to_datetime(facts[column])
            return facts[["start", "end", "val", "filed"]]
    return pd.DataFrame(columns=["start", "end", "val", "filed"])


def split_adjust(facts: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """Put each fact on today's share basis: divide by splits after its filing."""
    if splits.empty:
        return facts
    split_dates = pd.DatetimeIndex(splits.index)
    if split_dates.tz is not None:
        split_dates = split_dates.tz_localize(None)
    factors = [splits[split_dates > filed].prod() for filed in facts["filed"]]
    return facts.assign(val=facts["val"] / pd.Series(factors, index=facts.index))


def ttm_history(facts: pd.DataFrame) -> pd.DataFrame:
    """Rebuild TTM EPS as known at each filing: columns PeriodEnd, Filed, TTM_EPS."""
    empty = pd.DataFrame(columns=["PeriodEnd", "Filed", "TTM_EPS"])
    if facts.empty:
        return empty

    # First time each (start, end) period was reported = what investors saw then.
    facts = (
        facts.sort_values("filed")
        .drop_duplicates(subset=["start", "end"], keep="first")
        .assign(days=lambda f: (f["end"] - f["start"]).dt.days)
    )
    annual = facts[facts["days"].between(*ANNUAL_DAYS)]

    def near(frame: pd.DataFrame, column: str, target: pd.Timestamp) -> pd.DataFrame:
        return frame[(frame[column] - target).abs() <= DATE_TOLERANCE]

    rows = []
    for _, fy in annual.iterrows():
        rows.append({"PeriodEnd": fy["end"], "Filed": fy["filed"], "TTM_EPS": fy["val"]})

    # 10-Q year-to-date figures: the longest sub-annual period ending on each date.
    ytd = (
        facts[facts["days"] < ANNUAL_DAYS[0]]
        .sort_values("days")
        .drop_duplicates(subset="end", keep="last")
    )
    for _, current in ytd.iterrows():
        prior_fy = near(annual, "end", current["start"] - pd.Timedelta(days=1))
        prior_ytd = near(
            near(facts, "end", current["end"] - pd.DateOffset(years=1)),
            "start",
            current["start"] - pd.DateOffset(years=1),
        )
        prior_ytd = prior_ytd[(prior_ytd["days"] - current["days"]).abs() <= 10]
        if prior_fy.empty or prior_ytd.empty:
            continue
        components = [current, prior_fy.iloc[0], prior_ytd.iloc[0]]
        rows.append(
            {
                "PeriodEnd": current["end"],
                "Filed": max(c["filed"] for c in components),
                "TTM_EPS": prior_fy.iloc[0]["val"] + current["val"] - prior_ytd.iloc[0]["val"],
            }
        )

    if not rows:  # e.g. a new registrant with no full year filed yet
        return empty
    return (
        pd.DataFrame(rows)
        .sort_values(["PeriodEnd", "Filed"])
        .drop_duplicates(subset="PeriodEnd", keep="first")
        .reset_index(drop=True)
    )


def fetch_shares_history(cik: int, agent: str) -> pd.DataFrame:
    """Shares outstanding as reported on each filing's cover page.

    Columns: AsOf (the count's date), Filed, Shares. Companies with several
    share classes report a count per class, which this endpoint omits, so
    they come back empty (and get an estimated market cap instead).
    """
    columns = ["AsOf", "Filed", "Shares"]
    frames = []
    for registrant in (*PREDECESSOR_CIKS.get(cik, ()), cik):
        data = _get_json(SHARES_URL.format(cik=registrant), agent)
        if data and "shares" in data.get("units", {}):
            frames.append(pd.DataFrame(data["units"]["shares"]))
    if not frames:
        return pd.DataFrame(columns=columns)
    facts = pd.concat(frames, ignore_index=True)
    facts = facts[facts["form"].isin(PERIODIC_FORMS)]
    # One count per cover-page date; if a filing lists several different
    # counts for the same date it is per-class data we can't attribute.
    consistent = facts.groupby(["end", "filed"])["val"].transform("nunique") == 1
    facts = (
        facts[consistent]
        .sort_values("filed")
        .drop_duplicates(subset="end", keep="first")
    )
    return pd.DataFrame(
        {
            "AsOf": pd.to_datetime(facts["end"]),
            "Filed": pd.to_datetime(facts["filed"]),
            "Shares": facts["val"].astype(float),
        }
    ).reset_index(drop=True)


def _fetch_per_ticker(
    tickers: list[str],
    agent: str,
    build: Callable[[str, int], pd.DataFrame],
    columns: list[str],
    what: str,
) -> pd.DataFrame:
    """Run `build(ticker, cik)` for each ticker and stack the results.

    Tickers with no usable EDGAR data get one all-NaN row so the cache records
    that they were tried and they are not re-fetched on every run. Tickers
    whose fetch *errored* get no row at all, so the next run retries them.
    """
    cik_map = fetch_cik_map(agent)
    frames = []
    for ticker in tickers:
        history = pd.DataFrame(columns=columns)
        cik = cik_map.get(ticker.upper())
        if cik is None:
            logger.warning("No SEC CIK for %s; no EDGAR %s", ticker, what)
        else:
            try:
                history = build(ticker, cik)
            except Exception as exc:  # network/JSON errors: skip, retry next run
                logger.warning(
                    "EDGAR %s failed for %s (will retry next run): %s", what, ticker, exc
                )
                continue
            if history.empty:
                logger.info("No usable EDGAR %s for %s", what, ticker)
        if history.empty:
            history = pd.DataFrame({column: [None] for column in columns})
        frames.append(history.assign(Ticker=ticker))
    if not frames:
        return pd.DataFrame(columns=["Ticker", *columns])
    return pd.concat(frames, ignore_index=True)[["Ticker", *columns]]


def fetch_ttm_history(tickers: list[str], agent: str) -> pd.DataFrame:
    """TTM EPS history for each ticker: columns Ticker, PeriodEnd, Filed, TTM_EPS."""

    def build(ticker: str, cik: int) -> pd.DataFrame:
        facts = split_adjust(fetch_eps_facts(cik, agent), yf.Ticker(ticker).splits)
        return ttm_history(facts)

    return _fetch_per_ticker(tickers, agent, build, ["PeriodEnd", "Filed", "TTM_EPS"], "EPS")


def fetch_shares(tickers: list[str], agent: str) -> pd.DataFrame:
    """Shares-outstanding history for each ticker: columns Ticker, AsOf, Filed, Shares."""
    return _fetch_per_ticker(
        tickers, agent, lambda _, cik: fetch_shares_history(cik, agent),
        ["AsOf", "Filed", "Shares"], "share counts",
    )
