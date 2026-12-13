"""
semn/data/sources/edgar.py
==========================
Free fundamentals for Phase 2: shares outstanding, book equity and net income from
SEC EDGAR company facts (public domain), each with the date it was **filed**.

Companies are found by CIK, and CIKs and GICS sectors come from dated Wikipedia
revisions (:mod:`semn.data.sources.wikipedia`).  Run after the price download:

    DATA_USER_AGENT="Your Name you@example.com" python -m semn.data.sources.edgar --root data/store

Both sites ask automated clients to say who they are and refuse anonymous ones, so
``DATA_USER_AGENT`` is required; it is sent to sec.gov and wikipedia.org.

Free-data limits (decision D1)
------------------------------
* Tagged filings start in 2009-2011, so earlier dates have no size or value.
* Companies with several share classes report cover-page counts per class, which this
  API leaves out; the count then comes from the balance sheet or the EPS note.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Optional

import polars as pl

from semn.data import calendar
from semn.data.fundamentals import point_in_time
from semn.data.security_master import SecurityMaster
from semn.data.sources import wikipedia
from semn.data.sources.tiingo import NO_GICS, HttpGet, _http_get
from semn.data.store import ParquetStore

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
#: SEC allows 10 requests/second.
PAUSE = 0.2

#: ``(item, rank, taxonomy, tag, unit)``; see ``semn.data.fundamentals`` for rank.
CONCEPTS = [
    ("shares", 0, "dei", "EntityCommonStockSharesOutstanding", "shares"),
    ("shares", 1, "us-gaap", "CommonStockSharesOutstanding", "shares"),
    ("shares", 2, "us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares"),
    ("shares", 3, "us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", "shares"),
    ("book", 0, "us-gaap", "StockholdersEquity", "USD"),
    ("book", 1, "us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD"),
    ("net_income", 0, "us-gaap", "NetIncomeLoss", "USD"),
    ("net_income", 1, "us-gaap", "ProfitLoss", "USD"),
]
#: Berkshire counts shares in class A equivalents; one class A share converts into 1,500 class B.
SHARE_MULTIPLIER = {"BRK-B": 1500.0}
_FACTS = {"cik": pl.Int64, "item": pl.Utf8, "rank": pl.Int64, "as_of": pl.Date, "filed": pl.Date, "value": pl.Float64}


def fetch_facts(ciks: list[int], cache_dir: str | Path, user_agent: str, http_get: HttpGet = _http_get, pause: float = PAUSE) -> None:
    """Download each company's facts (gzip) into ``cache_dir/<cik>.json.gz``; a company without any gets an empty file."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    for cik in ciks:
        path = cache / f"{cik}.json.gz"
        if path.exists():
            continue
        time.sleep(pause)
        status, body = http_get(FACTS_URL.format(cik=cik), {"User-Agent": user_agent, "Accept-Encoding": "gzip"})
        if status == 404:
            body = b""
        elif status != 200:
            raise RuntimeError(f"SEC returned HTTP {status} for CIK {cik}; check DATA_USER_AGENT, then rerun to continue")
        path.with_suffix(".tmp").write_bytes(body)
        path.with_suffix(".tmp").replace(path)


def parse_facts(cik: int, raw: bytes) -> pl.DataFrame:
    """``cik, item, rank, as_of, filed, value`` for :data:`CONCEPTS` in one company-facts file."""
    facts = json.loads(gzip.decompress(raw))["facts"] if raw else {}
    rows = []
    for item, rank, taxonomy, tag, unit in CONCEPTS:
        for f in facts.get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, []):
            end, filed = date.fromisoformat(f["end"]), date.fromisoformat(f["filed"])
            if item == "net_income" and not 350 <= (end - date.fromisoformat(f["start"])).days <= 380:
                continue  # full fiscal years only
            # Only the cover page counts shares as they stood on its date; the statements
            # restate theirs for any split that happened before filing.
            as_of = filed if item == "shares" and taxonomy != "dei" else end
            rows.append((cik, item, rank, as_of, filed, float(f["val"])))
    return pl.DataFrame(rows, schema=_FACTS, orient="row")


def link_facts(facts: pl.DataFrame, ciks: pl.DataFrame) -> pl.DataFrame:
    """
    Facts keyed by ``security_id`` instead of CIK.

    A company that reorganised (Google → Alphabet) has several CIKs over time.  The
    latest one wins from its first filing on; that also drops a wrong CIK Wikipedia
    corrected later.  *ciks* is ``security_id, cik, valid_from``.
    """
    linked = facts.join(ciks.group_by("security_id", "cik").agg(pl.col("valid_from").max()), on="cik")
    first = linked.group_by("security_id", "valid_from").agg(pl.col("filed").min().alias("first")).sort("security_id", "valid_from")
    until = first.with_columns(
        pl.col("first").reverse().cum_min().reverse().shift(-1).over("security_id").fill_null(date(9999, 12, 31)).alias("until")
    )
    return (
        linked.join(until.select("security_id", "valid_from", "until"), on=["security_id", "valid_from"])
        .filter(pl.col("filed") < pl.col("until"))
        .select("security_id", "item", "rank", "as_of", "filed", "value")
    )


def ingest(
    store: ParquetStore,
    user_agent: str,
    cache_dir: str | Path,
    http_get: HttpGet = _http_get,
    pause: float = PAUSE,
) -> dict[str, int]:
    """
    Add ``gics``, ``ciks`` and ``fundamentals`` to a *store* already filled by ``tiingo.ingest``.

    ``fundamentals`` is the daily ``date, security_id, market_cap, book, net_income`` panel.
    """
    cache = Path(cache_dir)
    master = SecurityMaster(store.scan("tickers").collect(), NO_GICS)
    prices = store.scan("prices").select("date", "security_id", "close").collect()
    sessions = calendar.sessions(prices["date"].min(), prices["date"].max())
    months = sessions.dt.month_start().unique().sort().to_list()

    snapshots = wikipedia.load_snapshots(months, cache / "wikipedia", user_agent, http_get)
    gics = wikipedia.history(snapshots, master, ["gics_sector", "gics_industry"])
    ciks = wikipedia.history(snapshots, master, ["cik"])
    SecurityMaster(master.tickers, gics)  # refuses overlapping sector history before anything is written

    wanted = ciks.join(prices.select("security_id").unique(), on="security_id")["cik"].unique().sort().to_list()
    fetch_facts(wanted, cache / "edgar", user_agent, http_get, pause)
    facts = pl.concat([pl.DataFrame(schema=_FACTS), *(parse_facts(c, (cache / "edgar" / f"{c}.json.gz").read_bytes()) for c in wanted)])
    facts = link_facts(facts, ciks).with_columns(
        pl.col("value") * pl.when(pl.col("item") == "shares")
        .then(pl.col("security_id").str.split("@").list.first().replace_strict(SHARE_MULTIPLIER, default=1.0, return_dtype=pl.Float64))
        .otherwise(1.0)
    )
    tables = {"gics": gics, "ciks": ciks, "fundamentals": point_in_time(prices, store.scan("splits").collect(), facts)}
    for name, df in tables.items():
        store.write(name, df)
    return {name: df.height for name, df in tables.items()}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download free sectors and fundamentals (Wikipedia + SEC EDGAR).")
    parser.add_argument("--root", default="data/store", help="ParquetStore folder filled by semn.data.sources.tiingo")
    parser.add_argument("--cache", default="data/cache", help="download cache folder")
    args = parser.parse_args(argv)
    user_agent = os.environ.get("DATA_USER_AGENT")
    if not user_agent:
        print('Set DATA_USER_AGENT="Your Name you@example.com" (SEC and Wikipedia refuse anonymous clients).', file=sys.stderr)
        return 1
    for name, n in ingest(ParquetStore(args.root), user_agent, args.cache).items():
        print(f"{name:22s} {n:>10,d} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
