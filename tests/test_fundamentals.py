"""
tests/test_fundamentals.py
============================
Phase 2 data: dated GICS sectors and CIKs (Wikipedia), filings (SEC EDGAR), the
filing-date join, and the whole factor build on a simulated market.  Fully offline.
"""

from __future__ import annotations

import gzip
import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from semn.data import ParquetStore, SecurityMaster, calendar
from semn.data.fundamentals import point_in_time
from semn.data.sources import edgar, wikipedia
from semn.data.sources.tiingo import NO_GICS
from semn.factors import build

FAR = date(9999, 12, 31)

# The three row styles the page has used (2010, 2014-19, 2021 onwards).
WIKI_2010 = """Intro {{x|y}}
{|  class="wikitable sortable"
|+ S&P 500 component stocks
! [[Ticker symbol]] !! Company !! [[SEC filing]]s !! [[Global Industry Classification Standard|GICS]] Sector
|-
|	{{NyseSymbol|MMM}}	||	[[3M Company]]	||	[http://www.sec.gov/x?CIK=MMM&action=getcompany reports]	||	Industrials
|-
|	{{NyseSymbol|T}}	||	[[AT&T Inc.]]	||	[http://www.sec.gov/x reports]	||	Telecommunications Services
|}
"""
WIKI_2021 = """{| class="wikitable" id="other"
! Date !! Added
|-
| 2020 || X
|}
{| class="wikitable sortable" id="constituents"
|-
![[Ticker symbol|Symbol]]
! Security !![[SEC filing]]s !! [[GICS]] Sector !! GICS Sub-Industry !! Headquarters Location !! Date first added<ref>{{cite web|url=a|title=b}}</ref> !! [[Central Index Key|CIK]] !! Founded
|-
|{{NyseSymbol|BRK.B}}
|[[Berkshire Hathaway]]||[https://www.sec.gov/x reports] || Financials     ||  Multi-Sector Holdings ||     [[Omaha, Nebraska]] || 2010-02-16|| 0001067983 || 1839
|-
|{{NyseSymbol|T}}
|[[AT&T|AT&T Inc.]]||[https://www.sec.gov/x reports] || Communication Services || Integrated Telecommunication Services || [[Dallas]] || 1983-11-30 ||  0000732717 
|1983
|-
|{{NyseSymbol|MMM}}
|[[3M]]||[https://www.sec.gov/x reports] || LOL HACKED || Industrial Conglomerates || x || || 0000066740 || 1902
|}
"""


class TestWikipedia:
    def test_old_and_new_table_formats(self):
        assert wikipedia.parse_constituents(WIKI_2010).rows() == [
            ("MMM", "Industrials", None, None), ("T", "Telecommunication Services", None, None),
        ]
        assert wikipedia.parse_constituents(WIKI_2021).rows() == [
            ("BRK-B", "Financials", "Multi-Sector Holdings", 1067983),
            ("T", "Communication Services", "Integrated Telecommunication Services", 732717),
            ("MMM", None, "Industrial Conglomerates", 66740),  # a vandalised sector is unknown, not a new sector
        ]

    def test_page_without_the_table_raises(self):
        with pytest.raises(ValueError, match="no S&P 500 constituents"):
            wikipedia.parse_constituents("{|\n! a !! b\n|-\n| 1 || 2\n|}")

    def test_history_changes_on_the_snapshot_that_shows_it_and_follows_renames(self):
        master = SecurityMaster(pl.DataFrame({
            "security_id": ["META@2012", "META@2012"], "ticker": ["FB", "META"],
            "valid_from": [date(2012, 5, 18), date(2022, 6, 9)], "valid_to": [date(2022, 6, 9), FAR],
        }), NO_GICS)
        snaps = pl.DataFrame({
            "date": [date(2018, 9, 1), date(2018, 10, 1), date(2022, 7, 1)], "ticker": ["FB", "FB", "META"],
            "gics_sector": ["Information Technology", "Communication Services", "Communication Services"],
        })
        assert wikipedia.history(snaps, master, ["gics_sector"]).rows() == [
            ("META@2012", "Information Technology", date(1900, 1, 1), date(2018, 10, 1)),
            ("META@2012", "Communication Services", date(2018, 10, 1), FAR),
        ]


def _fact(end, filed, val, start=None):
    return {"end": end, "filed": filed, "val": val, **({"start": start} if start else {})}


def _company(shares, book=(), income=()):
    return gzip.compress(json.dumps({"facts": {
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": list(shares)}}},
        "us-gaap": {"StockholdersEquity": {"units": {"USD": list(book)}}, "NetIncomeLoss": {"units": {"USD": list(income)}}},
    }}).encode())


class TestEdgar:
    def test_only_full_year_income_is_kept(self):
        facts = edgar.parse_facts(1, _company([], income=[
            _fact("2020-12-31", "2021-02-10", 100, "2020-01-01"), _fact("2020-12-31", "2021-02-10", 30, "2020-10-01")]))
        assert facts["value"].to_list() == [100.0]
        assert edgar.parse_facts(1, b"").is_empty()  # a company without tagged filings

    def test_latest_cik_wins_from_its_first_filing(self):
        facts = pl.DataFrame({"cik": [1, 1, 2, 2], "item": "book", "rank": 0, "as_of": [date(2015, 6, 30), date(2016, 6, 30)] * 2,
                              "filed": [date(2015, 8, 1), date(2016, 8, 1), date(2015, 11, 1), date(2016, 8, 1)],
                              "value": [1.0, 2.0, 3.0, 4.0]})
        ciks = pl.DataFrame({"security_id": ["G", "G"], "cik": [1, 2], "valid_from": [date(1900, 1, 1), date(2017, 1, 1)]})
        assert sorted(edgar.link_facts(facts, ciks)["value"]) == [1.0, 3.0, 4.0]

    def test_fetch_resumes_and_explains_refusal(self, tmp_path):
        calls = []

        def http(url, headers):
            calls.append((url[-15:], headers["User-Agent"]))
            return (404, b"nope") if "0000000001" in url else (403, b"")

        with pytest.raises(RuntimeError, match="DATA_USER_AGENT"):
            edgar.fetch_facts([1, 2], tmp_path, "me", http, pause=0)
        assert (tmp_path / "1.json.gz").read_bytes() == b"" and not (tmp_path / "2.json.gz").exists()
        with pytest.raises(RuntimeError):
            edgar.fetch_facts([1, 2], tmp_path, "me", http, pause=0)
        assert [c[0] for c in calls] == ["0000000001.json", "0000000002.json", "0000000002.json"]

    def test_cli_requires_contact(self, monkeypatch, capsys):
        monkeypatch.delenv("DATA_USER_AGENT", raising=False)
        assert edgar.main([]) == 1 and "DATA_USER_AGENT" in capsys.readouterr().err


def _pit(days, close, facts, splits=()):
    prices = pl.DataFrame({"date": days, "security_id": "A", "close": close}, schema_overrides={"close": pl.Float64})
    splits = pl.DataFrame(list(splits), schema={"security_id": pl.Utf8, "ex_date": pl.Date, "ratio": pl.Float64}, orient="row")
    facts = pl.DataFrame(facts, schema={"security_id": pl.Utf8, "item": pl.Utf8, "rank": pl.Int64, "as_of": pl.Date,
                                        "filed": pl.Date, "value": pl.Float64}, orient="row")
    return point_in_time(prices, splits, facts)


class TestPointInTime:
    def test_known_only_after_filing_and_comparatives_ignored(self):
        days = [date(2021, 2, 9), date(2021, 2, 10), date(2021, 2, 11), date(2021, 5, 4)]
        out = _pit(days, [10.0] * 4, [
            ("A", "book", 0, date(2020, 12, 31), date(2021, 2, 10), 500.0),
            ("A", "book", 0, date(2021, 3, 31), date(2021, 5, 3), 600.0),
            ("A", "book", 0, date(2020, 12, 31), date(2021, 5, 3), 555.0),  # last year's figure repeated in the new filing
        ])
        assert out["book"].to_list() == [None, None, 500.0, 600.0]

    def test_market_cap_is_continuous_through_a_split(self):
        days = [date(2020, 8, 28), date(2020, 8, 31), date(2020, 11, 2)]
        out = _pit(days, [400.0, 100.0, 100.0], [
            ("A", "shares", 0, date(2020, 7, 17), date(2020, 7, 31), 1000.0),
            ("A", "shares", 0, date(2020, 10, 16), date(2020, 10, 30), 4000.0),
        ], splits=[("A", date(2020, 8, 31), 4.0)])
        assert out["market_cap"].to_list() == [400_000.0] * 3

    def test_share_count_in_wrong_units_is_skipped(self):
        filed = [date(2020, m, 1) for m in (2, 5, 8, 11)]
        out = _pit([date(2020, 11, 5)], [10.0], [("A", "shares", 0, d, d, v) for d, v in zip(filed, [1e6, 1e6, 1e6, 1e3])])
        assert out["market_cap"].item() == 1e7

    def test_expired_source_falls_back_to_the_next(self):
        """A company that stops reporting one share count (new share class) uses the next best."""
        facts = [("A", "shares", 0, date(2020, 1, 31), date(2020, 2, 1), 100.0)]
        facts += [("A", "shares", 1, d, d, 150.0) for d in (date(2020, 2, 1), date(2021, 2, 1))]
        out = _pit([date(2020, 3, 2), date(2021, 3, 1), date(2022, 3, 1)], [1.0] * 3, facts)
        assert out["market_cap"].to_list() == [100.0, 150.0, None]


# ---------------------------------------------------------------------------
# End to end on a simulated market
# ---------------------------------------------------------------------------

SECTORS = ["Energy", "Financials", "Utilities"]


@pytest.fixture(scope="module")
def market(tmp_path_factory):
    """120 stocks, 3 sectors, 2 years; filings and Wikipedia pages served by a fake web."""
    root, rng = tmp_path_factory.mktemp("market"), np.random.default_rng(0)
    store, n = ParquetStore(root / "store"), 120
    days = calendar.sessions("2019-01-02", "2021-06-30").to_list()
    t, sector = len(days), np.arange(n) % 3
    mkt, sec = rng.normal(0.0004, 0.01, t), rng.normal(0, 0.006, (t, 3))
    beta = rng.uniform(0.5, 1.5, n)
    rets = mkt[:, None] * beta + sec[:, sector] + rng.normal(0, 0.015, (t, n))
    close = 50 * np.cumprod(1 + rets, axis=0)
    ids = [f"S{i:03d}@2019" for i in range(n)]
    frame = lambda sid, px: pl.DataFrame({"date": days, "security_id": sid, "close": px, "volume": 1e7})
    prices = pl.concat([frame(s, close[:, i]) for i, s in enumerate(ids)] + [frame("SPY@2019", 300 * np.cumprod(1 + mkt))])
    none = {"security_id": pl.Utf8, "ex_date": pl.Date}
    store.write("prices", prices)
    store.write("splits", pl.DataFrame(schema={**none, "ratio": pl.Float64}))
    store.write("dividends", pl.DataFrame(schema={**none, "amount": pl.Float64}))
    store.write("delistings", pl.DataFrame(schema={"security_id": pl.Utf8, "delist_date": pl.Date, "delist_return": pl.Float64, "performance_related": pl.Boolean}))
    store.write("benchmark", pl.DataFrame({"security_id": ["SPY@2019"]}))
    store.write("membership", pl.DataFrame({"security_id": ids, "index": "SP500", "entry_date": days[0], "exit_date": FAR}))
    store.write("tickers", pl.DataFrame({"security_id": ids, "ticker": [s[:4] for s in ids], "valid_from": days[0], "valid_to": FAR}))

    page = '{|\n! Symbol !! GICS Sector !! GICS Sub-Industry !! CIK\n' + "".join(
        f"|-\n| {s[:4]} || {SECTORS[k]} || x || {i + 1:010d}\n" for i, (s, k) in enumerate(zip(ids, sector))) + "|}"
    quarters = [date(2018, 11, 1) + timedelta(days=91 * q) for q in range(12)]

    def http(url, headers):
        assert headers["User-Agent"] == "tester t@example.com"
        if "wikipedia" in url:
            return 200, json.dumps({"query": {"pages": [{"revisions": [{"slots": {"main": {"content": page}}}]}]}}).encode()
        i = int(url.split("CIK")[1][:10])
        return 200, _company(
            [_fact(str(q), str(q), i * 1e6) for q in quarters], [_fact(str(q), str(q), i * 2e7 + 1e8 * (i % 7)) for q in quarters],
            [_fact(str(q), str(q), i * 3e6 - 1e7 * (i % 5), str(q - timedelta(days=364))) for q in quarters])

    counts = edgar.ingest(store, "tester t@example.com", root / "cache", http, pause=0)
    return store, counts, build.build(store), mkt, sec, days


def test_build_recovers_the_simulated_market(market):
    store, counts, bias, mkt, sec, days = market
    assert counts["gics"] == counts["ciks"] == 120 and store.scan("fundamentals").collect()["market_cap"].drop_nulls().len() > 0
    f = store.scan("factor_returns").collect().sort("date")
    assert f.columns[1:4] == [f"sector:{s}" for s in SECTORS] and f.columns[4:] == build.FACTORS
    # The row dated t holds the return from t to t+1: sector spreads must match the *next* day's truth.
    at = [days.index(d) + 1 for d in f["date"]]
    spread = (f["sector:Energy"] - f["sector:Utilities"]).to_numpy()
    assert np.corrcoef(spread, sec[at, 0] - sec[at, 2])[0, 1] > 0.8
    assert np.corrcoef(f["beta"].to_numpy(), mkt[at])[0, 1] > 0.7  # ~0.9 is the ceiling at this noise; betas are estimated


def test_build_residuals_are_orthogonal_and_exposures_neutral(market):
    store = market[0]
    x = store.scan("exposures").join(store.scan("residuals"), on=["date", "security_id"]).collect()
    w = pl.col("market_cap").sqrt()
    by_day = x.group_by("date").agg(*[((w * pl.col(c) * pl.col("resid")).sum() / w.sum()).alias(c) for c in build.FACTORS])
    assert by_day.select(pl.max_horizontal(pl.col(build.FACTORS).abs().max())).item() < 1e-10
    cap = pl.col("market_cap")
    mean = x.group_by("date").agg(*[((cap * pl.col(c)).sum() / cap.sum()).alias(c) for c in build.FACTORS])
    assert mean.select(pl.max_horizontal(pl.col(build.FACTORS).abs().max())).item() < 1e-10


def test_risk_report_is_calibrated_and_denoising_helps(market):
    store, _, bias, *_ = market
    d = store.scan("risk_diagnostics").collect()
    assert d["psd"].all() and d["symmetric"].all()
    cond = dict(d.group_by("estimator").agg(pl.col("condition_number").median()).iter_rows())
    assert max(cond["ledoit_wolf"], cond["rmt"], cond["factor_model"]) < cond["sample"]
    stat = {(p, e): (b, v) for p, e, b, v in bias.iter_rows()}
    for e in ("ledoit_wolf", "rmt", "factor_model"):
        assert stat["equal_weight", e][0] == pytest.approx(1, abs=0.2) and stat["dollar_neutral", e][0] == pytest.approx(1, abs=0.15)
        assert stat["min_variance", e][1] < stat["min_variance", "sample"][1]  # less estimation error to exploit


def test_risk_forecast_uses_no_future_data(market):
    """Wrecking every return after a month end must not change that month's forecast."""
    store = market[0]
    panel, returns = build.factor_panel(store)
    f, e = store.scan("factor_returns").collect(), store.scan("residuals").collect()
    day = calendar.rebalance_dates(panel["date"].unique().sort())[-2]
    cols = ["estimator", "portfolio", "forecast_vol"]
    honest = build.risk_report(panel, returns, f, e, [day])[1].select(cols)
    wrecked = build.risk_report(
        panel,
        returns.with_columns(pl.when(pl.col("date") > day).then(0.5).otherwise("ret").alias("ret")),
        f.with_columns(pl.when(pl.col("date") >= day).then(9.0).otherwise(pl.col(c)).alias(c) for c in f.columns[1:]),
        e.with_columns(pl.when(pl.col("date") >= day).then(9.0).otherwise("resid").alias("resid")), [day])[1].select(cols)
    assert honest.equals(wrecked)
