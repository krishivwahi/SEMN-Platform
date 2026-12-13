"""
semn/factors/build.py
==========================
Phase 2 end to end: data store → exposures, factor and residual returns, risk report.

    python -m semn.factors.build --root data/store

Run after ``semn.data.sources.tiingo`` and ``semn.data.sources.edgar``.  Writes to the same store:

``exposures``         ``date, security_id, market_cap, sector`` + standardized styles
``factor_returns``    daily return of every sector and style
``residuals``         ``date, security_id, resid``: what Phase 3 tries to predict
``risk_diagnostics``  per month and estimator: symmetry, smallest eigenvalue, condition number
``risk_forecasts``    per day, estimator and test portfolio: realized return and forecast volatility

A row dated *t* in ``factor_returns`` and ``residuals`` holds the return from t to t+1.
"""

from __future__ import annotations

import argparse
from datetime import date

import numpy as np
import polars as pl

from semn.data import LiquidityFilter, ParquetStore, SecurityMaster, UniverseBuilder, calendar, total_returns
from semn.factors.covariance import asset_covariance, bias_statistic, diagnostics, factor_covariance, ledoit_wolf, rmt_clip, specific_variance
from semn.factors.exposures import FUNDAMENTAL_STYLES, STYLES, standardize, style_exposures
from semn.factors.risk_model import fit_factor_returns, next_returns

_KEY = "security_id"
FACTORS = STYLES + FUNDAMENTAL_STYLES
#: Fewer priced, sized and classified stocks than this cannot support ~18 factors.
MIN_NAMES = 100
#: Trailing sessions behind each risk forecast, and sessions each one is tested on.
WINDOW, HORIZON = 252, 21


def factor_panel(store: ParquetStore) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(daily panel of standardized exposures with ``ret_next``, total returns) for liquid index members."""
    t = {n: store.scan(n).collect() for n in
         ["prices", "splits", "dividends", "delistings", "membership", "tickers", "gics", "fundamentals", "benchmark"]}
    returns = total_returns(t["prices"], t["splits"], t["dividends"], t["delistings"])
    market = returns.join(t["benchmark"], on=_KEY).select("date", "ret")
    sessions = calendar.sessions(t["prices"]["date"].min(), t["prices"]["date"].max())

    universe = UniverseBuilder(t["membership"], t["prices"], t["fundamentals"], sessions).build_panel(
        sessions.to_list(), index="SP500", **LiquidityFilter().as_kwargs()
    )
    panel = (
        SecurityMaster(t["tickers"], t["gics"]).attach_gics(universe)
        .select("date", _KEY, "market_cap", pl.col("gics_sector").alias("sector"))
        .drop_nulls()
        .filter(pl.len().over("date") >= MIN_NAMES)
        .join(style_exposures(returns, market, t["fundamentals"]), on=["date", _KEY])
    )
    # A style with no data yet (beta in the first months) would be all zeros: start once every style exists.
    ready = panel.group_by("date").agg((pl.col(f).is_not_null().mean() > 0.5) for f in FACTORS)
    ready = ready.filter(pl.all_horizontal(FACTORS)).select("date")
    panel = standardize(panel.join(ready, on="date"), FACTORS, weight="market_cap")
    return panel.join(next_returns(returns), on=["date", _KEY], how="left").sort("date", _KEY), returns


def risk_report(
    panel: pl.DataFrame,
    returns: pl.DataFrame,
    factor_returns: pl.DataFrame,
    residuals: pl.DataFrame,
    dates: list[date],
    seed: int = 0,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    On each of *dates*, estimate Σ four ways from data known that day and test it on the next ``HORIZON`` sessions.

    Estimators: sample covariance, Ledoit–Wolf, RMT clipping, factor model.  Test portfolios:
    equal weight, 20 random dollar-neutral, and each estimator's own minimum-variance
    portfolio (the one that exploits estimation error the most).
    """
    rng = np.random.default_rng(seed)
    wide = returns.pivot(on=_KEY, index="date", values="ret").sort("date")
    days = wide["date"].to_list()
    position = {d: i for i, d in enumerate(days)}
    diag_rows, forecast_parts = [], []
    for day in dates:
        i = position[day]
        # A row dated d holds the return d → d+1, so only rows before today are known.
        known_f = factor_returns.filter(pl.col("date") < day)
        if known_f.height < WINDOW or i + 1 >= len(days):
            continue
        today = panel.filter(pl.col("date") == day).join(specific_variance(residuals.filter(pl.col("date") < day)), on=_KEY).sort(_KEY)
        history = wide[i - WINDOW + 1: i + 1].select(today[_KEY].to_list())
        today = today.filter(pl.Series([history[s].null_count() == 0 for s in history.columns], dtype=pl.Boolean))
        ids, n = today[_KEY].to_list(), today.height
        if n < 2:
            continue
        R = history.select(ids).to_numpy()
        ahead = wide[i + 1: i + 1 + HORIZON]
        realized = ahead.select(ids).fill_null(0.0).to_numpy()  # nothing held after a delisting

        names, F = factor_covariance(known_f)
        X = np.column_stack([
            (today["sector"] == f.removeprefix("sector:")).to_numpy() if f.startswith("sector:") else today[f].to_numpy()
            for f in names
        ]).astype(float)
        noise = rng.normal(size=(20, n))
        noise -= noise.mean(axis=1, keepdims=True)
        tests = {"equal_weight": np.full((1, n), 1 / n), "dollar_neutral": noise / np.abs(noise).sum(axis=1, keepdims=True)}
        estimates = {
            "sample": np.cov(R.T),
            "ledoit_wolf": ledoit_wolf(R)[0],
            "rmt": rmt_clip(R),
            "factor_model": asset_covariance(X, F, today["specific_var"].to_numpy()),
        }
        for estimator, S in estimates.items():
            diag_rows.append({"date": day, "estimator": estimator, "names": n, **diagnostics(S)})
            mv = np.linalg.pinv(S, hermitian=True).sum(axis=1)  # the sample covariance can be singular
            for portfolio, W in {**tests, "min_variance": mv[None, :] / mv.sum()}.items():
                vol = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
                r = realized @ W.T
                forecast_parts.append(pl.DataFrame({
                    "date": np.repeat(np.array(ahead["date"].to_list(), dtype="datetime64[D]"), len(W)),
                    "estimator": estimator, "portfolio": portfolio,
                    "realized": r.ravel(), "forecast_vol": np.tile(vol, len(r)),
                }))
    if not diag_rows:
        raise ValueError(f"no risk forecast possible: {WINDOW} sessions of factor returns are needed before a month end")
    return pl.DataFrame(diag_rows), pl.concat(forecast_parts)


def bias_table(forecasts: pl.DataFrame) -> pl.DataFrame:
    """Bias statistic (≈ 1 is calibrated) and annualized realized volatility per portfolio and estimator."""
    rows = [
        (portfolio, estimator, bias_statistic(g["realized"].to_numpy(), g["forecast_vol"].to_numpy()), g["realized"].std() * 252 ** 0.5)
        for (portfolio, estimator), g in forecasts.group_by("portfolio", "estimator", maintain_order=True)
    ]
    return pl.DataFrame(rows, schema=["portfolio", "estimator", "bias", "realized_vol"], orient="row").sort("portfolio", "estimator")


def build(store: ParquetStore) -> pl.DataFrame:
    """Write every Phase 2 table to *store*; returns :func:`bias_table`."""
    panel, returns = factor_panel(store)
    if panel.is_empty():
        raise ValueError(f"no date has {MIN_NAMES} liquid members with a sector, a market cap and every style exposure")
    factor_returns, residuals = fit_factor_returns(panel, FACTORS, weight="market_cap", sector="sector")
    diag, forecasts = risk_report(panel, returns, factor_returns, residuals, calendar.rebalance_dates(panel["date"].unique().sort()).to_list())
    for name, df in {"exposures": panel.drop("ret_next"), "factor_returns": factor_returns, "residuals": residuals,
                     "risk_diagnostics": diag, "risk_forecasts": forecasts}.items():
        store.write(name, df)
    return bias_table(forecasts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build factor exposures, factor returns, residuals and the risk report.")
    parser.add_argument("--root", default="data/store", help="ParquetStore folder")
    store = ParquetStore(parser.parse_args(argv).root)
    bias = build(store)
    exposures = store.scan("exposures").collect()
    print(f"{exposures.height:,} stock-days, {exposures['date'].n_unique():,} dates from {exposures['date'].min()}")
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, float_precision=3):
        print(store.scan("risk_diagnostics").group_by("estimator").agg(
            pl.col("condition_number").median(), pl.col("psd").all()).sort("estimator").collect())
        print(bias)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
