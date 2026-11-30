"""Build one feature table per (venue, coin) from raw hourly files.

    raw trades (hour by hour) -> trade bars  ─┐
                                              ├─> join on bar-end time -> features
    raw book   (hour by hour) -> book bars   ─┘

Only bars are kept in memory (one row per bar), so months of data fit easily.
The order-book state is carried from one hour file to the next. Series ids
look like ``binance.BTCUSDT`` and are stored in the ``asset`` column; the
``venue`` and ``symbol`` columns hold the two parts.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import polars as pl

from maic import io
from maic.config import FeatureConfig
from maic.data.cryptohftdata import VENUES, raw_hours, venue_symbol
from maic.data.normalize import normalize_book, normalize_trades
from maic.features.book import BookState, photos_to_bars, replay
from maic.features.build import bars_to_features, regularize_bars, trades_to_bars
from maic.timegrid import seconds_to_bars

log = logging.getLogger(__name__)


def series_id(venue: str, symbol: str) -> str:
    return f"{venue}.{symbol}"


def split_series_id(asset: str) -> tuple[str, str]:
    venue, _, symbol = asset.partition(".")
    return venue, symbol


ID_COLUMNS = {"time", "asset", "venue", "symbol"}


def mark_trade_gaps(feats: pl.DataFrame, present_hours: set, bar_seconds: int, warmup_bars: int) -> pl.DataFrame:
    """Flag bars whose trade hour file is missing, and blank their trade numbers.

    regularize_bars fills missing bars with zero volume, which is right for a
    quiet minute but wrong for an outage (no file = we don't know). So:
      qc_trades_present  the bar's hour file exists
      qc_trades_warm     present AND at least `warmup_bars` bars since the last
                         missing bar or the start of the table (rolling
                         windows no longer reach into the gap)
    Trade-derived columns are set to null where the hour is missing.
    """
    hour = (pl.col("time") - pl.duration(seconds=bar_seconds)).dt.truncate("1h")
    hours = pl.DataFrame({"_hour": sorted(present_hours)}, schema={"_hour": feats.schema["time"]}) \
        .with_columns(pl.lit(True).alias("qc_trades_present"))
    df = feats.with_columns(hour.alias("_hour")).join(hours, on="_hour", how="left") \
        .with_columns(pl.col("qc_trades_present").fill_null(False)).drop("_hour").sort("time")
    absent = (~pl.col("qc_trades_present")).cast(pl.Int32)
    seg = absent.cum_sum()                                    # new segment after each missing bar
    since = pl.int_range(pl.len()).over(seg)                  # bars since segment start
    df = df.with_columns((pl.col("qc_trades_present") & (since >= warmup_bars)).alias("qc_trades_warm"))
    trade_cols = [c for c in df.columns if c not in ID_COLUMNS and not c.startswith(("book_", "qc_"))
                  and c != "mid_last"]
    return df.with_columns([pl.when(pl.col("qc_trades_present")).then(pl.col(c)).otherwise(None).alias(c)
                            for c in trade_cols])


def build_series(root: str, venue: str, symbol: str, start: date, end: date,
                 cfg: FeatureConfig | None = None, sample_seconds: float = 1.0,
                 with_book: bool = True, known: set | None = None) -> tuple[pl.DataFrame, dict]:
    """Returns (features table, stats). Stats count hours, book gaps, snapshots.

    known: optional set of stored raw paths (one listing instead of a lookup per hour).
    """
    cfg = cfg or FeatureConfig()
    ex = VENUES.get(venue, venue)
    vsym = venue_symbol(ex, symbol)
    stats = {"asset": series_id(venue, symbol), "trade_hours": 0, "book_hours": 0}

    trade_bars, prev_price, present = [], None, set()
    for d, h, path in raw_hours(root, ex, "trades", vsym, start, end, known):
        present.add(datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc))
        tr = normalize_trades(io.read_parquet(path))
        if tr.is_empty():
            continue
        trade_bars.append(trades_to_bars(tr, cfg.bar_seconds, cfg.log_return_clip, prev_price))
        prev_price = float(tr["price"][-1])
        stats["trade_hours"] += 1
    if not trade_bars:
        raise FileNotFoundError(f"no raw trades for {venue} {symbol} in {start}..{end}")
    bars = regularize_bars(pl.concat(trade_bars), cfg.bar_seconds)
    feats = bars_to_features(bars, cfg)
    warm = max(seconds_to_bars(w, cfg.bar_seconds) for w in cfg.windows_s)
    feats = mark_trade_gaps(feats, present, cfg.bar_seconds, warm)

    if with_book:
        state = BookState()
        book_bars = []
        stats["book_hour_breaks"] = 0
        expected = None
        for d, h, path in raw_hours(root, ex, "orderbook", vsym, start, end, known):
            hour_start = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
            if expected is not None and hour_start != expected:
                state.valid = False          # an hour file is missing: the old book can't be trusted
                stats["book_hour_breaks"] += 1
            expected = hour_start + timedelta(hours=1)
            rows = normalize_book(io.read_parquet(path))
            photos, state = replay(rows, sample_seconds, start=hour_start + timedelta(seconds=sample_seconds),
                                   end=hour_start + timedelta(hours=1, seconds=sample_seconds), state=state)
            if not photos.is_empty():
                book_bars.append(photos_to_bars(photos, cfg.bar_seconds))
            stats["book_hours"] += 1
        stats.update(book_rows=state.n_rows, book_snapshots=state.n_snapshots, book_gaps=state.n_gaps)
        if book_bars:
            bb = pl.concat(book_bars, how="diagonal_relaxed").unique("time", keep="first").sort("time")
            feats = feats.join(bb, on="time", how="left")

    sid = series_id(venue, symbol)
    feats = feats.with_columns(pl.lit(sid).alias("asset"), pl.lit(venue).alias("venue"),
                               pl.lit(symbol).alias("symbol"))
    return feats, stats
