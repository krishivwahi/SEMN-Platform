# SEMN — Systematic Equity Research Platform

A research platform for **market-neutral US equity strategies**, built phase by phase:
point-in-time data → factor risk model → cross-sectional ranking → portfolio optimizer →
validation (CPCV, Deflated Sharpe Ratio) → tear-sheet. Python and Polars; a C++20
execution core is planned for Phase 6. Full plan and status: [ROADMAP.md](ROADMAP.md).

**Status:** Phase 1 (point-in-time data layer) and Phase 2 (factor risk model) are built and tested.
The factor model has been validated on simulated markets with known answers; the run on real data is next.

## What Phase 1 does

- **Survivorship-bias-free S&P 500 universe.** Index membership is applied point in time
  (`entry ≤ t < exit`), including companies that were later acquired or delisted.
- **Permanent security IDs.** Every row is keyed by `security_id`, never by ticker, so ticker
  changes (FB → META) and reused tickers (MRNA before and after Moderna) cannot mix two companies.
- **Raw prices only.** The $5 price floor and 20-day dollar volume use what actually traded that day;
  total returns are built from raw prices plus splits, dividends and delisting returns.
- **NYSE calendar.** Staleness and windows are counted in real trading sessions.
- **Reproducible snapshots.** Each universe build is saved under a hash of its contents, with a
  manifest of input-file hashes, parameters and code revision; the hash is checked on load.
- **Data-quality report.** Coverage, missing bars, duplicates, bad prices, unexplained
  >50% moves, split-day volume and membership gaps.

On the free data sources, 85% (2010) to 99.6% (2024) of historical S&P 500 members map to a
security with prices; the rest are listed in an `unmapped_membership` report. Known gaps of free
data (no delisting returns, sectors edited by volunteers) are recorded under D1 in the roadmap.

## What Phase 2 does

- **Fundamentals by filing date.** Shares, book equity and net income from SEC EDGAR are used from the
  day after they were filed, never from the period they describe. Share counts are carried through splits.
- **Sectors as they were.** GICS sectors come from monthly historical revisions of Wikipedia's S&P 500
  table, so a 2018 reclassification is not visible in 2017 and acquired companies keep their sector.
- **Factor model.** Beta, size, book-to-price, earnings yield, 12-1 momentum, reversal, volatility and sector
  factors; a daily cross-sectional regression gives factor returns and the residuals Phase 3 will predict.
- **Risk forecasts, tested out of sample.** The factor model, Ledoit–Wolf and random-matrix denoising are
  compared with the sample covariance every month on the following 21 sessions.

## Layout

```
semn/data/
├── calendar.py            NYSE sessions, rebalance dates
├── security_master.py     security_id with dated ticker and GICS history
├── corporate_actions.py   total returns, delisting returns
├── fundamentals.py        market cap and accounting values by filing date
├── universe.py            point-in-time universe and exclusion report
├── quality.py             data-quality report
├── store.py               Parquet store (year partitions)
├── snapshot.py            content-hashed snapshots + manifests
├── clickhouse_loader.py   optional ClickHouse tick/bar backend
└── sources/               free adapters (Tiingo, S&P 500 membership, Wikipedia sectors, SEC EDGAR)
semn/factors/
├── exposures.py           beta, momentum, reversal, volatility, size, value; standardization
├── risk_model.py          cross-sectional WLS: factor returns and residuals
├── covariance.py          XFXᵀ + D, Ledoit–Wolf, RMT denoising, diagnostics, bias statistic
└── build.py               end to end: store → exposures, factor returns, residuals, risk report
tests/                     offline tests; no network or API key needed
```

## Run

```bash
pip install -e ".[dev]"
pytest                      # 125 tests
```

Download the free data (key from tiingo.com; the free tier allows 50 requests/hour, so a
2010+ build takes about 15 hours and resumes where it stopped):

```bash
export TIINGO_API_KEY=...
python -m semn.data.sources.tiingo --start 2010-01-01 --root data/store --cache data/cache
```

Then add sectors and fundamentals, and build the factor model. SEC and Wikipedia ask automated
clients to identify themselves, so give a name and contact address:

```bash
export DATA_USER_AGENT="Your Name you@example.com"
python -m semn.data.sources.edgar --root data/store --cache data/cache
python -m semn.factors.build --root data/store
```

Vendor data stays in `data/`, which is git-ignored (Tiingo's terms forbid redistribution).
