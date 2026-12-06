# AlphaLab

A small, self-contained quantitative research project: a cross-sectional
**value + momentum** strategy on the S&P 500, backtested point-in-time and
benchmarked against SPY. Everything runs locally on a laptop — the default
run makes two batch price downloads, caches them to disk (~4 MB), and
completes in seconds.

## Strategy

1. **Universe** — rebuilt at every rebalance: the largest companies (default 100) by market cap *on that date* among those that were S&P 500 members *on that date*, so companies that later shrank or left the index are included while they qualified.
2. **Factors**, evaluated at each rebalance date using only data up to that date:
   - *Value*: trailing P/E = price as of the rebalance date ÷ the trailing-12-month EPS known on that date, from SEC filings (lower is better). Negative-earnings names are excluded from the value ranking.
   - *Momentum*: trailing 126-trading-day (~6 month) return (higher is better).
3. **Selection** — stocks are ranked on each factor, ranks are averaged, and the top 5 composite names are held equal-weight.
4. **Rebalancing** — quarterly.
5. **Evaluation** — the last 30% of the sample is an out-of-sample test window; strategy and SPY returns are measured over the same dates and summarized by one shared metrics function (total/annualized return, volatility, Sharpe).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Three entry points, all driving the same `alphalab` package:

```bash
python -m alphalab                 # headless run: holdings + metrics table
streamlit run app.py               # interactive dashboard at localhost:8501
```

For the step-by-step walkthrough, open `notebooks/research.ipynb` in VS Code
(or any Jupyter frontend) and select the `.venv` kernel.

Useful flags: `python -m alphalab --universe-size 50 --years 3 --top-n 10`.

## Project layout

```
src/alphalab/
├── config.py      # Settings dataclass + data paths
├── data.py        # membership, market caps, EPS, and prices with on-disk caches
├── edgar.py       # point-in-time TTM EPS from SEC EDGAR filings
├── universe.py    # point-in-time index membership + market-cap ranking
├── factors.py     # Factor interface, Momentum, Value
├── selection.py   # rank-based composite selection
├── metrics.py     # the single shared performance-metrics function
├── backtest.py    # quarterly point-in-time backtest
├── pipeline.py    # end-to-end orchestration (CLI/notebook/app all use this)
└── plotting.py    # matplotlib chart
app.py             # Streamlit UI (UI only — no strategy logic)
notebooks/research.ipynb
data/              # committed snapshots + gitignored price cache
archive/           # original Colab notebooks kept for reference
```

## Data and caching

- `data/sp500_membership.csv`, `data/sp500_market_caps.csv`,
  `data/shares_history.csv` and `data/eps_history.csv` are committed snapshots, so a fresh clone never
  fires per-ticker requests. Rebuilding them (`python -m alphalab --refresh`)
  makes one yfinance `.info` request per company that was an index member
  during the window (~580) plus the SEC requests below, and takes several
  minutes — it is deliberately opt-in.
- `data/sp500_membership.csv` is historical S&P 500 membership (each
  ticker's join and leave dates) from the MIT-licensed
  [fja05680/sp500](https://github.com/fja05680/sp500) dataset. Ticker
  renames where Yahoo files the history under the new symbol (BK→BNY,
  FI→FISV, MMC→MRSH) are mapped in `RENAMED_TICKERS` in `data.py`.
- `data/shares_history.csv` is shares outstanding from each 10-Q/10-K cover
  page, dated by filing. Market cap on a date = that day's close
  (split-adjusted, not dividend-adjusted) × the latest share count filed
  before it, restated for any later splits.
- `data/eps_history.csv` is point-in-time trailing-12-month EPS built from
  SEC EDGAR 10-Q/10-K filings: one row per filing, dated by when it was
  filed. Fetching it (on refresh, or when a ticker is missing from the
  snapshot) needs a contact User-Agent, which the SEC requires:

  ```bash
  export SEC_USER_AGENT="Your Name you@example.com"
  ```
- Prices are fetched in a single batch `yf.download` and cached as parquet
  in `data/cache/`, keyed by ticker set and date range. Reruns are fully
  offline. Delete `data/cache/` at any time to reclaim space or force fresh
  data; a default run recreates ~2 MB per date range.
- To shrink the footprint further, lower `universe_size` or `data_years` in
  `Settings` (or the CLI flags / app sidebar).

## Methodology notes and known limitations

Stated up front because they matter for interpreting the results:

- **Residual survivorship bias.** The universe is point-in-time (members
  and market caps as of each rebalance), but companies that were acquired or
  taken private (e.g. EA, Kellanova, Hologic) have no remaining Yahoo price
  history, so they drop out while they were still members. Acquisitions
  usually happen at a premium, so this slightly *understates* returns. The
  membership snapshot is only as current as the upstream dataset.
- **Some historical market caps are estimated.** Most companies (~95%) use
  SEC share counts. Multi-class companies (Alphabet, Berkshire, Visa, …)
  report shares per class, which the SEC endpoint omits, and any company
  whose SEC-based market cap today is >25% off Yahoo's is distrusted; both
  fall back to today's market cap × (close then ÷ close now), which ignores
  buybacks and share issuance (median error ~3% vs the SEC figure).
  (Earlier versions ranked the universe by *today's* market caps and index
  list, which only included companies that later became large — e.g. WDC
  was held from Sep 2025, when it ranked ~#237.)
- **Point-in-time EPS is approximate between annual reports.** Each
  rebalance uses the latest trailing-12-month EPS filed with the SEC before
  that date, as originally reported (later restatements ignored) and
  adjusted for subsequent stock splits. For 10-Q filings, TTM EPS is
  rebuilt as prior full year + current YTD − prior-year YTD, which is close
  but not exact because share counts change. EPS counts as known on the
  filing date, usually a few weeks after the earnings release, so the
  signal lags slightly — a conservative choice. (Earlier versions divided
  historical prices by a single current EPS snapshot, which leaked future
  earnings into the value factor.)
- **No transaction costs or slippage.** Quarterly turnover on a 5-stock book
  is modest, but costs are not modeled.
- **Single train/test split.** One out-of-sample window; results are
  period-sensitive. The train window is used only as factor lookback history —
  no parameters are fitted to it.

## Roadmap

- Max drawdown and turnover in the metrics table
- Simple transaction-cost model
- Walk-forward evaluation instead of a single split
- Unit tests for metrics and selection
