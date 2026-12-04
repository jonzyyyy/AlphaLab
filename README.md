# AlphaLab

A small, self-contained quantitative research project: a cross-sectional
**value + momentum** strategy on the S&P 500, backtested point-in-time and
benchmarked against SPY. Everything runs locally on a laptop — the default
run makes two batch price downloads, caches them to disk (~0.5 MB), and
completes in seconds.

## Strategy

1. **Universe** — the largest S&P 500 names by market cap (default 100).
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
├── data.py        # universe, EPS, and price loading with on-disk caches
├── edgar.py       # point-in-time TTM EPS from SEC EDGAR filings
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

- `data/sp500_market_caps.csv` and `data/eps_history.csv` are committed
  snapshots, so a fresh clone never fires per-ticker requests. Rebuilding
  them (`python -m alphalab --refresh`) makes one yfinance `.info` request
  per ticker (~500 for the full universe) and takes several minutes — it is
  deliberately opt-in.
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
  data; a default run recreates ~0.5 MB.
- To shrink the footprint further, lower `universe_size` or `data_years` in
  `Settings` (or the CLI flags / app sidebar).

## Methodology notes and known limitations

Stated up front because they matter for interpreting the results:

- **Survivorship bias.** The universe is *today's* S&P 500 membership applied
  historically. Companies that left the index are absent, which flatters
  returns.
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
- Point-in-time universe membership
- Unit tests for metrics and selection
