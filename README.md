# AlphaLab

[![CI](https://github.com/jonzyyyy/AlphaLab/actions/workflows/ci.yml/badge.svg)](https://github.com/jonzyyyy/AlphaLab/actions/workflows/ci.yml)

A **value + momentum** stock-selection strategy on the S&P 500, backtested
**point-in-time**: every decision uses only the prices, earnings, index
membership and share counts that were public on that date, rebuilt from SEC
EDGAR filings. The strategy is benchmarked against SPY.

The project is as much about the backtest as the strategy. The first version
returned **109%** out-of-sample. Most of that came from data the strategy
could not have known at the time. Removing those biases one at a time took it
to **7%**, below SPY's 13% over the same period.

![Out-of-sample return as each bias was removed](assets/bias_fixes.png)

## Removing look-ahead and survivorship bias

Each step is one commit. The returns are the same out-of-sample window
(Sep 2025 to late 2026, the 100 largest members, 5 stocks held), measured when
the fix was made.

| Step | What was wrong | Fix | Return |
|---|---|---|---|
| Naive backtest ([`07268c8`](https://github.com/jonzyyyy/AlphaLab/commit/07268c8)) | — | — | 108.8% |
| One-day look-ahead ([`aa02628`](https://github.com/jonzyyyy/AlphaLab/commit/aa02628)) | Stocks were scored on the closing price of the rebalance day, then bought at that same close. | Score on the previous trading day's close. | 115.3% |
| Frozen earnings ([`6731943`](https://github.com/jonzyyyy/AlphaLab/commit/6731943)) | P/E divided every historical price by *today's* EPS, so past decisions knew future earnings. | Rebuild trailing-12-month EPS from each 10-Q/10-K, as originally filed and dated by filing date, from SEC EDGAR XBRL data. | 57.5% |
| Survivorship bias ([`040a14b`](https://github.com/jonzyyyy/AlphaLab/commit/040a14b)) | The universe was *today's* S&P 500 ranked by *today's* market caps, which only contains companies that went on to do well. | Use historical index membership and rank by market cap on each rebalance date. | 8.1% |
| Estimated market caps ([`bf8904f`](https://github.com/jonzyyyy/AlphaLab/commit/bf8904f)) | Past market caps were estimated as today's cap scaled by the price change, which ignores buybacks and share issuance. | Shares outstanding from each filing's cover page × that day's close, with split adjustment and a sanity check against today's market cap. | 7.3% |

The step that moved the result most was survivorship bias. With today's
index list, the strategy could buy Western Digital in Sep 2025 because it is a
top-100 company *now*. At the time it ranked around #237 and was not a
candidate.

## Current result

With the defaults in [`config.py`](src/alphalab/config.py) (10 years of
data, the last 30% held out, the 300 largest members, 5 stocks held,
quarterly rebalancing, 10 bps trading cost):

![Growth of $10,000, strategy vs SPY](assets/equity_curve.png)

| Dec 2023 – Dec 2026 | Strategy | SPY |
|---|---|---|
| Total return | 139.3% | 64.4% |
| Annualized return | 33.9% | 18.1% |
| Annualized volatility | 24.3% | 16.0% |
| Sharpe ratio (rf = 0) | 1.40 | 1.13 |

### Transaction costs

Each rebalance trades from the drifted weights back to equal weights in the
new picks. The cost is the total weight traded × a cost per trade, taken off
that day's return. The strategy replaces most of its holdings each quarter,
so it trades **6.4× its value a year**.

| Cost per trade | 0 bps | 10 bps (default) | 25 bps | 50 bps | 100 bps |
|---|---|---|---|---|---|
| Total return | 143.9% | 139.3% | 132.4% | 121.5% | 101.0% |
| Sharpe ratio | 1.43 | 1.40 | 1.34 | 1.25 | 1.07 |

For large US stocks a realistic cost is around 5–10 bps (bid–ask spread plus
price impact; commissions are close to zero). The strategy would only fall
back to SPY's return at about **200 bps per trade**, so costs don't change
the conclusion; the concentration risks below matter far more.

**How much to trust this.** Not much on its own:
- With only 5 stocks, one or two holdings decide each quarter. For example,
  Micron's +181% in Q2 2026 added about 36 points in a single quarter.
- The result changes a lot with the universe size. I compared sizes from 25 to
  500 on an earlier window that overlaps this test period, so the test period
  is not fully untouched.
- Holding 20 stocks instead of 5 makes the results far more stable. In that
  comparison, the size that did best flipped between periods, and only the
  100-stock universe beat SPY in both, by 1–3 points.

The conclusion I draw is that the signal is weak and period-dependent, not
that the strategy reliably beats the market.

Charts and figures are regenerated with `python scripts/make_readme_charts.py`.
The bias-fix figures are fixed history; the current result moves as new
prices arrive.

## Strategy

1. **Universe:** at each rebalance, the largest S&P 500 members by market cap
   *on that date*, among companies that were members *on that date*.
2. **Factors,** computed from data available before the rebalance date:
   - *Value:* trailing P/E = price ÷ the latest trailing-12-month EPS filed
     with the SEC before that date. Lower is better. Companies with negative
     or stale (over 200 days old) earnings get no value score.
   - *Momentum:* return over the previous 126 trading days (about 6 months).
     Higher is better.
3. **Selection:** rank each factor, average the ranks, and buy the top
   names equal-weight. Holdings then drift with prices until the next
   rebalance, as they would in a real account.
4. **Rebalancing:** quarterly, scoring and trading at the previous trading
   day's close, with a flat cost per amount traded (default 10 bps).
5. **Evaluation:** the last 30% of the sample is out-of-sample. No
   parameters are fitted on the first 70%; it only provides lookback history.

## Testing

`pytest` runs 43 offline tests. Most of them check point-in-time behaviour,
for example:
- Factors are never evaluated on or after the rebalance date.
- A price jump on the rebalance day cannot affect that day's selection.
- An earnings filing or share count only counts from the day *after* it was
  filed.
- Companies join and leave the universe on their index membership dates.
- Trailing EPS is rebuilt correctly from 10-K and 10-Q filings, ignoring
  later restatements, and adjusted for stock splits.
- Holdings drift with prices, and costs equal exactly turnover × rate
  (replacing every holding costs twice the rate).

To check that the tests catch real bugs, I reintroduced the original
look-ahead and filing-date bugs: six tests failed.

GitHub Actions runs `ruff` (lint), `pyright` (type checking) and `pytest` on
every push, on Python 3.11 and 3.13.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # the package plus pytest, ruff and pyright
pip install -r requirements.txt    # adds Streamlit, Plotly and Jupyter for the app and notebook
```

```bash
python -m alphalab                 # run the backtest: holdings and metrics table
streamlit run app.py               # interactive dashboard at localhost:8501
pytest                             # tests
```

Options: `python -m alphalab --universe-size 100 --years 4 --top-n 20 --cost-bps 25`.
The notebook `notebooks/research.ipynb` walks through each step.

The committed data snapshots cover the default settings, so a fresh clone
runs without SEC requests. Settings that need data for other companies, such
as a larger universe or more years, fetch it from SEC EDGAR. The SEC requires
a contact User-Agent for this, read from an environment variable so it never
lands in the repository:

```bash
export SEC_USER_AGENT="Your Name you@example.com"
```

## Project layout

```
src/alphalab/
├── config.py      # Settings dataclass and data paths
├── data.py        # membership, market caps, EPS, share counts and prices, with on-disk caches
├── edgar.py       # point-in-time TTM EPS and share counts from SEC EDGAR filings
├── universe.py    # point-in-time index membership and market-cap ranking
├── factors.py     # Factor interface, Momentum, Value
├── selection.py   # rank-based composite selection
├── metrics.py     # performance metrics shared by every entry point
├── backtest.py    # quarterly point-in-time backtest
├── pipeline.py    # end-to-end orchestration (CLI, notebook and app all use this)
└── plotting.py    # matplotlib chart
tests/             # offline unit tests
scripts/           # README chart generation
app.py             # Streamlit UI (no strategy logic)
notebooks/research.ipynb
data/              # committed snapshots; price cache is gitignored
```

## Data

| File | Contents | Source |
|---|---|---|
| `data/sp500_membership.csv` | Each ticker's S&P 500 join and leave dates | [fja05680/sp500](https://github.com/fja05680/sp500) (MIT) |
| `data/eps_history.csv` | Trailing-12-month EPS per filing, dated by filing date | SEC EDGAR XBRL (10-Q/10-K) |
| `data/shares_history.csv` | Shares outstanding from each filing's cover page | SEC EDGAR XBRL |
| `data/sp500_market_caps.csv` | Current market caps, used for the fallback estimate | Yahoo Finance |
| `data/cache/` (gitignored) | Daily prices, cached as parquet | Yahoo Finance via yfinance |

`python -m alphalab --refresh` rebuilds everything. That makes several
hundred requests and takes a few minutes, so it is opt-in.

Details:
- **Trailing EPS:** a 10-K gives full-year EPS directly. For a 10-Q it is
  prior full year + current year-to-date − prior year-to-date. Only the first
  reported value of each period is used, and each figure is divided by any
  stock splits after it was filed, so it matches split-adjusted prices.
- **Market cap on a date:** that day's close (adjusted for splits, not
  dividends) × the latest share count filed before it.
- **Ticker renames:** BK→BNY, FI→FISV and MMC→MRSH are mapped in
  `RENAMED_TICKERS` in `data.py`, because Yahoo files their history under the
  new symbol.

## Known limitations

- **Acquired companies are missing.** Companies that were bought or taken
  private (e.g. Electronic Arts, Kellanova, Hologic) have no remaining price
  history on Yahoo, so they drop out while they were still index members.
  Acquisitions usually happen at a premium, so this slightly *understates*
  returns.
- **Some market caps are estimated.** About 95% of companies use SEC share
  counts. Companies with several share classes (Alphabet, Berkshire, Visa, …)
  report shares per class, which this SEC endpoint omits. They, and any
  company whose SEC-based market cap today is more than 25% off Yahoo's,
  fall back to today's market cap × (close then ÷ close now). That estimate
  ignores buybacks and issuance; its median error against SEC figures is
  about 3%.
- **Quarterly trailing EPS is approximate.** The 10-Q arithmetic is close but
  not exact, because share counts change during the year. EPS counts as known
  on the filing date, usually a few weeks after the earnings release, which is
  a conservative lag.
- **Costs are a flat rate per trade.** Real costs are higher for smaller
  stocks and larger orders; the sensitivity table above covers a wide range.
- **One train/test split,** and a small portfolio, so results depend heavily
  on the period (see above).

## Next steps

- Walk-forward evaluation instead of a single split
- Factor diagnostics: information coefficient and decile returns
- Regression on the Fama-French factors, to separate any alpha from known
  value and market exposure
