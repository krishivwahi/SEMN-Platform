# SEMN: Systematic Equity Market-Neutral Research Platform

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

SEMN is a research platform for cross-sectional, market-neutral strategies on S&P 500 equities.
It is designed around point-in-time data: every input is used only from the date it was publicly known.

The data layer and the factor risk model are implemented. Alpha modelling, portfolio construction,
validation and execution are planned.

| Stage | Scope | Status |
|---|---|---|
| Data | Point-in-time universe, total returns, reproducible snapshots | Complete |
| Risk | Factor exposures, factor and residual returns, covariance estimation | Implemented; tested on simulated data |
| Alpha | Cross-sectional ranking of residual returns | Next |
| Portfolio | Constrained optimizer, transaction costs, reference backtester | Planned |
| Validation | Combinatorial purged cross-validation, Deflated Sharpe Ratio, capacity | Planned |
| Execution | C++20 core with Python parity tests | Planned |
| Reporting | Tear sheet and deterministic replay | Planned |

No performance results are reported yet: the model has not been run on real market data.

## Methodology

### Point-in-time data

- **Universe.** Historical S&P 500 membership, including companies later acquired or delisted, filtered
  by raw price (at least $5) and 20-day average dollar volume (at least $25M) as of each date.
- **Identifiers.** Securities are keyed by a permanent `security_id`, so a ticker change (FB to META)
  does not split a company's history and a reused ticker does not merge two companies.
- **Returns.** Total returns are computed from raw prices, splits, dividends and delisting returns.
- **Fundamentals.** SEC filings are used from the day after filing, not from the period end they describe.
- **Sectors.** GICS classifications are taken as published at the time, so later reclassifications are not
  visible in earlier periods.
- **Reproducibility.** Universe snapshots are content-hashed and stored with a manifest of input hashes,
  parameters and code revision.

### Factor risk model

Daily returns are decomposed by cross-sectional weighted least squares, with weights proportional to
the square root of market cap:

$$r_{t+1} = X_t f_{t+1} + \varepsilon_{t+1}$$

$X_t$ holds sector indicators and seven style exposures: beta, size, book-to-price, earnings yield,
12-1 month momentum, short-term reversal and volatility. Styles are winsorized and standardized to a
cap-weighted mean of zero and unit standard deviation. The residuals $\varepsilon$ are the prediction
target for the alpha stage.

Asset covariance combines exponentially weighted factor covariance $F$ and specific variance $D$:

$$\Sigma = X F X^\top + D$$

It is compared each month with the sample covariance, Ledoit–Wolf shrinkage and Marchenko–Pastur
eigenvalue clipping. Every estimate is tested on the following 21 sessions using bias statistics and
the realized volatility of minimum-variance portfolios.

## Data sources and limitations

| Data | Source |
|---|---|
| Prices, splits, dividends | [Tiingo](https://www.tiingo.com) |
| Index membership | [fja05680/sp500](https://github.com/fja05680/sp500) |
| GICS sectors, company identifiers | Dated revisions of Wikipedia's S&P 500 list |
| Shares outstanding, book equity, net income | [SEC EDGAR](https://www.sec.gov/edgar) |

- **Residual survivorship bias.** 85% of index members in 2010 map to a security in the price source,
  rising to 99.6% in 2024. Unmapped members are reported, not silently dropped.
- **Delisting returns are unavailable** from these sources and default to zero, which overstates the
  returns of failed companies.
- **Share counts** of companies with several share classes are approximate.
- **Sectors** come from a community-edited source, sampled monthly.

## Getting started

Requires Python 3.11 or later.

```bash
git clone https://github.com/krishivwahi/SEMN-Platform.git
cd SEMN-Platform
pip install -e ".[dev]"
pytest
```

The test suite runs offline and needs no API keys.

To build the dataset and the risk model, set a free Tiingo API key and the contact details that the SEC
asks automated clients to provide:

```bash
export TIINGO_API_KEY="your-key"
export DATA_USER_AGENT="Your Name you@example.com"

python -m semn.data.sources.tiingo --start 2010-01-01   # prices and membership
python -m semn.data.sources.edgar                       # sectors and fundamentals
python -m semn.factors.build                            # exposures, returns, risk report
```

The price download takes about 15 hours on Tiingo's free tier and can be resumed. Downloaded data is
stored in `data/` and is not redistributed.

## Project structure

```
semn/
├── data/        Universe, corporate actions, fundamentals, storage, data-quality checks
│   └── sources/ Tiingo, SEC EDGAR, Wikipedia and index-membership adapters
└── factors/     Exposures, cross-sectional regression, covariance, end-to-end build
tests/           Offline test suite
```

## License

[MIT](LICENSE). For research and education only; not investment advice.
