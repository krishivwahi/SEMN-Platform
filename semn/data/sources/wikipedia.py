"""
semn/data/sources/wikipedia.py
==========================
Point-in-time GICS sectors and SEC company numbers (CIK) from dated revisions of
Wikipedia's "List of S&P 500 companies" (CC BY-SA).

One revision per month: the last one saved before the month starts, so a sector
change is never known before someone published it.  The table carries sectors from
2010 and CIKs from 2014; because old revisions keep companies that were later
acquired or failed, both are free of survivorship bias from those years on.

Free-data limits (decision D1): edited by volunteers, not S&P; a company that left
the index before CIKs were added (2014) has no CIK.  A security's first known value
also covers the time before it (a gap of at most a month for new members).
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import polars as pl

from semn.data.security_master import SecurityMaster
from semn.data.sources.sp500_github import FAR, normalise_ticker
from semn.data.sources.tiingo import HttpGet, _http_get, download

URL = (
    "https://en.wikipedia.org/w/api.php?action=query&prop=revisions&titles=List%20of%20S%26P%20500%20companies"
    "&rvlimit=1&rvdir=older&rvprop=ids%7Ctimestamp%7Ccontent&rvslots=main&format=json&formatversion=2"
    "&rvstart={day}T00:00:00Z"
)
#: The 11 GICS sectors, plus the one renamed in September 2018.
SECTORS = {
    "Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials", "Health Care",
    "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities", "Telecommunication Services",
}
_ALIASES = {"Telecommunications Services": "Telecommunication Services", "Telecommunications": "Telecommunication Services"}
_SCHEMA = {"ticker": pl.Utf8, "gics_sector": pl.Utf8, "gics_industry": pl.Utf8, "cik": pl.Int64}


def _clean(cell: str) -> str:
    """Visible text of one wikitext cell."""
    cell = re.sub(r"<ref[^>]*/>|<ref.*?</ref>|<!--.*?-->|<[^>]+>", "", cell, flags=re.S)
    cell = re.sub(r"\{\{(?:[^{}|]*\|)*([^{}|]*)\}\}", r"\1", cell)           # {{NyseSymbol|MMM}} → MMM
    cell = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", cell)       # [[a|b]] → b
    cell = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", cell)
    return cell.replace("&amp;", "&").replace("&nbsp;", " ").strip()


def parse_constituents(wikitext: str) -> pl.DataFrame:
    """``ticker, gics_sector, gics_industry, cik`` from the page's constituents table (unknown values null)."""
    for table in re.findall(r"^(\{\|.*?)^\|\}", wikitext, flags=re.S | re.M):
        header, *rows = re.split(r"^\|-.*$", re.sub(r"\A.*\n(?:\|\+.*\n)?(?:\|-.*\n)?", "", table), flags=re.M)
        names = [_clean(c).lower() for c in re.split(r"^!|!!", header, flags=re.M)[1:]]
        col = {
            key: next((i for i, n in enumerate(names) if test(n)), None)
            for key, test in {
                "ticker": lambda n: "symbol" in n,
                "gics_sector": lambda n: "sector" in n,
                "gics_industry": lambda n: "sub" in n and "industry" in n,
                "cik": lambda n: n in ("cik", "central index key"),
            }.items()
        }
        if col["ticker"] is None or col["gics_sector"] is None:
            continue
        out = []
        for row in rows:
            cells = [_clean(c) for c in re.split(r"^\||\|\|", row, flags=re.M)[1:]]
            get = {k: cells[i] if i is not None and i < len(cells) else "" for k, i in col.items()}
            sector = _ALIASES.get(get["gics_sector"], get["gics_sector"])
            if get["ticker"]:
                out.append((
                    get["ticker"],
                    sector if sector in SECTORS else None,  # a vandalised or misplaced cell is unknown, not a new sector
                    get["gics_industry"] or None,
                    int(get["cik"]) if get["cik"].isdigit() else None,
                ))
        return pl.DataFrame(out, schema=_SCHEMA, orient="row").with_columns(normalise_ticker()).unique("ticker", keep="first", maintain_order=True)
    raise ValueError("no S&P 500 constituents table found in this revision")


def load_snapshots(days: list[date], cache_dir: str | Path, user_agent: str, http_get: HttpGet = _http_get) -> pl.DataFrame:
    """The table as published on each of *days*: ``date`` + :func:`parse_constituents` columns."""
    frames = []
    for day in days:
        path = download(URL.format(day=day), Path(cache_dir) / f"{day}.json", http_get, {"User-Agent": user_agent})
        revision = json.loads(path.read_bytes())["query"]["pages"][0]["revisions"][0]
        frames.append(parse_constituents(revision["slots"]["main"]["content"]).select(pl.lit(day).alias("date"), pl.all()))
    return pl.concat(frames)


def history(snapshots: pl.DataFrame, master: SecurityMaster, cols: list[str]) -> pl.DataFrame:
    """
    Dated intervals ``security_id, *cols, valid_from, valid_to`` from monthly *snapshots*.

    An interval starts on the snapshot that first shows a new value and runs until the next change.
    """
    changed = pl.any_horizontal(pl.col(c).ne_missing(pl.col(c).shift().over("security_id")) for c in cols)
    first = pl.col("date") == pl.col("date").min().over("security_id")
    return (
        master.map_tickers(snapshots.drop_nulls(cols))
        .sort("security_id", "date")
        .filter(first | changed)
        .select(
            "security_id", *cols,
            pl.when(first).then(date(1900, 1, 1)).otherwise("date").alias("valid_from"),
            pl.col("date").shift(-1).over("security_id").fill_null(FAR).alias("valid_to"),
        )
    )
