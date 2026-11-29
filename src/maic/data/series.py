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

log = logging.getLogger(__name__)


def series_id(venue: str, symbol: str) -> str:
    return f"{venue}.{symbol}"


def split_series_id(asset: str) -> tuple[str, str]:
    venue, _, symbol = asset.partition(".")
    return venue, symbol


def build_series(root: str, venue: str, symbol: str, start: date, end: date,
                 cfg: FeatureConfig | None = None, sample_seconds: float = 1.0,
                 with_book: bool = True) -> tuple[pl.DataFrame, dict]:
    """Returns (features table, stats). Stats count hours, book gaps, snapshots."""
    cfg = cfg or FeatureConfig()
    ex = VENUES.get(venue, venue)
    vsym = venue_symbol(ex, symbol)
    stats = {"asset": series_id(venue, symbol), "trade_hours": 0, "book_hours": 0}

    trade_bars, prev_price = [], None
    for _d, _h, path in raw_hours(root, ex, "trades", vsym, start, end):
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

    if with_book:
        state = BookState()
        book_bars = []
        stats["book_hour_breaks"] = 0
        expected = None
        for d, h, path in raw_hours(root, ex, "orderbook", vsym, start, end):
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
