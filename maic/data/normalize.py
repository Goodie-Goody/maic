"""Turn venue files into one table format.

Trades  -> time, price, qty, is_buyer_maker, trade_id
Book    -> time, event_type, side, price, qty, first_update_id, final_update_id,
           prev_final_update_id   (one row per price level, file order kept)

CryptoHFTData stores price/quantity as strings and uses different time units
per venue, so units are detected from the size of the numbers.
"""

from __future__ import annotations

import polars as pl


def to_datetime_us(col: str) -> pl.Expr:
    """Integer epoch timestamp of unknown unit -> Datetime(us, UTC).

    Unit is guessed from magnitude (valid for dates between ~2001 and ~2286):
    >1e17 ns, >1e14 us, >1e11 ms, otherwise seconds.
    """
    x = pl.col(col).cast(pl.Int64)
    us = (pl.when(x > 10**17).then(x // 1000)
          .when(x > 10**14).then(x)
          .when(x > 10**11).then(x * 1000)
          .otherwise(x * 1_000_000))
    return us.cast(pl.Datetime("us", "UTC"))


def _pick_time(df: pl.DataFrame, candidates) -> str:
    for c in candidates:
        if c in df.columns and df[c].null_count() < df.height:
            return c
    raise ValueError(f"no usable time column among {candidates}")


def normalize_trades(df: pl.DataFrame) -> pl.DataFrame:
    tcol = _pick_time(df, ["trade_time", "event_time", "received_time"])
    out = df.select(
        to_datetime_us(tcol).alias("time"),
        pl.col("price").cast(pl.Float64),
        pl.col("quantity").cast(pl.Float64).alias("qty"),
        pl.col("is_buyer_maker").cast(pl.Boolean),
        (pl.col("trade_id").cast(pl.Int64) if "trade_id" in df.columns else pl.lit(None, pl.Int64)).alias("trade_id"),
    )
    # stable sort keeps exchange order for trades sharing a timestamp
    return out.sort("time", maintain_order=True)


def normalize_book(df: pl.DataFrame) -> pl.DataFrame:
    tcol = _pick_time(df, ["event_time", "transaction_time", "received_time"])
    opt = lambda c: (pl.col(c).cast(pl.Int64) if c in df.columns else pl.lit(None, pl.Int64)).alias(c)  # noqa: E731
    return df.select(
        to_datetime_us(tcol).alias("time"),
        pl.col("event_type").cast(pl.String),
        pl.col("side").cast(pl.String),
        pl.col("price").cast(pl.Float64),
        pl.col("quantity").cast(pl.Float64).alias("qty"),
        opt("first_update_id"), opt("final_update_id"), opt("prev_final_update_id"),
    )  # NOT re-sorted: the file order is the order to apply updates in
