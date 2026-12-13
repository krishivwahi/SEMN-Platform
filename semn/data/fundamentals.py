"""
semn/data/fundamentals.py
==========================
Point-in-time market cap and accounting values from dated filings (Phase 2).

A value is used from the day **after** its filing date (filings often arrive after
the close), never from the period end it describes, and expires when the company
stops filing.

Input schema (``facts``)
------------------------
``security_id, item, rank, as_of, filed, value``

* ``item``: ``shares``, ``book`` (common equity) or ``net_income`` (full fiscal year).
* ``rank``: preference among alternative sources of one item, 0 = best.  A worse one is
  used only while the better one is missing or expired.
* ``as_of``: the date a share count refers to; splits after it are applied to the count.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

_KEY = "security_id"

#: Days a filed value stays usable: quarterly values survive one late filing, annual ones a late 10-K.
MAX_AGE_DAYS = {"shares": 200, "book": 200, "net_income": 460}
#: A share count this many times above or below its recent median is a filing error (thousands vs units).
SHARE_JUMP = 5.0


def point_in_time(prices: pl.DataFrame, splits: pl.DataFrame, facts: pl.DataFrame) -> pl.DataFrame:
    """
    ``date, security_id, market_cap, book, net_income`` for every row of *prices*.

    ``market_cap`` = raw close × shares outstanding, with the share count carried through
    any split between the date it refers to and the price date.

    shortcut: each share class gets the whole company's share count at its own price, so a company
    with two listed classes (GOOG, GOOGL) is weighted twice; split it when class-level counts exist.
    """
    factor = (
        splits.select(_KEY, pl.col("ex_date").alias("d"), "ratio")
        .sort(_KEY, "d")
        .select(_KEY, "d", pl.col("ratio").cum_prod().over(_KEY).alias("factor"))
        .sort("d")
    )

    def split_factor(df: pl.DataFrame, on: str) -> pl.DataFrame:
        """Cumulative split ratio up to and including *on*."""
        return (
            df.sort(on).join_asof(factor, left_on=on, right_on="d", by=_KEY, check_sortedness=False)
            .with_columns(pl.col("factor").fill_null(1.0)).drop("d", strict=False)
        )

    known = (
        facts.filter(pl.col("value").is_finite() & ((pl.col("item") != "shares") | (pl.col("value") > 0)))
        .sort(_KEY, "item", "rank", "filed", "as_of")
        # Filings repeat last year's numbers as comparatives: keep a row only if no newer period is out already.
        .filter(pl.col("as_of") >= pl.col("as_of").cum_max().over(_KEY, "item", "rank"))
        .unique([_KEY, "item", "rank", "filed"], keep="last", maintain_order=True)
        .with_columns((pl.col("filed") + timedelta(days=1)).alias("known"))
    )
    shares = split_factor(known.filter(pl.col("item") == "shares"), "as_of").with_columns(pl.col("value") / pl.col("factor"))
    median = pl.col("value").rolling_median(5, min_samples=1).over(_KEY, "rank")
    shares = shares.sort(_KEY, "rank", "filed").filter(pl.col("value").is_between(median / SHARE_JUMP, median * SHARE_JUMP))

    out = split_factor(prices.select("date", _KEY, "close"), "date")
    for item, values in (("shares", shares), *((i, known.filter(pl.col("item") == i)) for i in ("book", "net_income"))):
        found = []
        for rank in sorted(values["rank"].unique()):
            name = f"{item}_{rank}"
            found.append(name)
            out = out.join_asof(
                values.filter(pl.col("rank") == rank).select("known", _KEY, pl.col("value").alias(name)).sort("known"),
                left_on="date", right_on="known", by=_KEY, tolerance=timedelta(days=MAX_AGE_DAYS[item]), check_sortedness=False,
            ).drop("known", strict=False)
        out = out.with_columns(pl.coalesce(*found, pl.lit(None, dtype=pl.Float64)).alias(item))
    return out.select(
        "date", _KEY, (pl.col("close") * pl.col("shares") * pl.col("factor")).alias("market_cap"), "book", "net_income",
    ).sort(_KEY, "date")
