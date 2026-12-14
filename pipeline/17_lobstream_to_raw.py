"""Turn crypto-lob-stream captures into the raw format MAIC's pipeline reads.

Part B of docs/results/FRESH_DAYS_DESIGN.md: the same minutes rebuilt from our
own capture instead of CryptoHFTData. Nothing in MAIC's book rebuild or
feature code changes: this script only rewrites crypto-lob-stream's Parquet
files into the CryptoHFTData raw layout and column names, so the frozen
pipeline (pipeline/02_build_features.py) runs on them unchanged.

    raw/<venue_id>/trades/<SYMBOL>/<YYYY-MM-DD>/<HH>.parquet
    raw/<venue_id>/orderbook/<SYMBOL>/<YYYY-MM-DD>/<HH>.parquet

Mapping (one row per price level, as in CryptoHFTData):
  order book  depth rows      -> event_type "update"
              snapshot rows   -> event_type "snapshot" (final_update_id = last_update_id)
              event_time      = the exchange's timestamp (exchange_ts); snapshots,
                                which have none, use our receive time
              row order       = our receive order (timestamp_ms), snapshots first
                                on a tie; event_time is kept non-decreasing in that order
              update ids      Binance U/u -> first/final; Bybit u -> first = final;
                              OKX prevSeqId/seqId -> prev_final/final (how MAIC
                              chains each venue, see maic.data.series.CHAIN_MODE)
  trades      trade_time = exchange_ts, is_buyer_maker = buyer_maker
Rows go to the UTC hour of our receive time.

Usage (pipeline-vm):
    python pipeline/17_lobstream_to_raw.py --src gs://crypto-lob-stream-2026-v2 \\
        --dest gs://maic-v2-data/lobstream_raw --start 2026-12-07 --end 2026-12-13
then build features with the frozen pipeline into a separate data root:
    python pipeline/02_build_features.py --config configs/v2_base.yaml \\
        --raw-root gs://maic-v2-data/lobstream_raw --data-root gs://maic-v2-data/lobstream_v2 \\
        --start 2026-12-07 --end 2026-12-13 --workers 9 \\
        --log-file logs/lobstream_features.log --status-file logs/lobstream_features_status.json \\
        --quality-file logs/lobstream_features_quality.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.data.cryptohftdata import VENUES, hours_between, local_path, venue_symbol  # noqa: E402

SERIES = [f"{v}.{s}" for v in ("binance", "bybit", "okx") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
NAME = re.compile(r"(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})(\d{2})(?:_dup\d+)?\.parquet$")
LOOKAHEAD = timedelta(minutes=20)     # a file named T holds rows up to T; flushes are <= 10 min apart


def lob_asset(venue: str, symbol: str) -> str:
    """crypto-lob-stream's folder name for a MAIC series (OKX uses BTC-USDT)."""
    return venue_symbol(venue, symbol) if venue.startswith("okx") else symbol


def file_time(path: str) -> datetime | None:
    m = NAME.search(path)
    if not m:
        return None
    d = date.fromisoformat(m.group(1))
    return datetime(d.year, d.month, d.day, int(m.group(2)), int(m.group(3)), int(m.group(4)), tzinfo=timezone.utc)


def index_files(src: str, table: str, venue: str, asset: str) -> list[tuple[datetime, str]]:
    out = []
    for p in io.list_all(io.join(src, table, venue, asset)):
        t = file_time(p)
        if t is not None:
            out.append((t, p))
    return sorted(out)


def files_for_hour(index, h0: datetime) -> list[str]:
    """Files that can hold rows received in [h0, h0 + 1 h)."""
    return [p for t, p in index if h0 < t <= h0 + timedelta(hours=1) + LOOKAHEAD]


def read_rows(paths: list[str], h0: datetime, cols: list[str]) -> pl.DataFrame:
    lo, hi = int(h0.timestamp() * 1000), int((h0 + timedelta(hours=1)).timestamp() * 1000)
    parts = []
    for p in paths:
        df = io.read_parquet(p, columns=cols, only_existing=True)
        if df.height:
            parts.append(df.filter((pl.col("timestamp_ms") >= lo) & (pl.col("timestamp_ms") < hi)))
    parts = [d for d in parts if d.height]
    return pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()


def book_rows(venue: str, depth: pl.DataFrame, snaps: pl.DataFrame) -> pl.DataFrame:
    frames = []
    if depth.height:
        ex = pl.col("exchange_ts") if "exchange_ts" in depth.columns else pl.lit(None, pl.Int64)
        first, final = pl.col("first_update_id").cast(pl.Int64), pl.col("last_update_id").cast(pl.Int64)
        if venue == "okx":            # prevSeqId / seqId
            ids = [pl.lit(None, pl.Int64).alias("first_update_id"), final.alias("final_update_id"),
                   first.alias("prev_final_update_id")]
        else:                         # Binance U/u; Bybit u (first == final)
            ids = [first.alias("first_update_id"), final.alias("final_update_id"),
                   pl.lit(None, pl.Int64).alias("prev_final_update_id")]
        frames.append(depth.with_row_index("_i").select(
            pl.col("timestamp_ms"), pl.lit(1).alias("_k"), pl.col("_i"),
            pl.when(ex > 0).then(ex).otherwise(pl.col("timestamp_ms")).alias("event_time"),
            pl.lit("update").alias("event_type"), pl.col("side"),
            pl.col("price").cast(pl.Float64), pl.col("quantity").cast(pl.Float64), *ids))
    if snaps.height:
        frames.append(snaps.with_row_index("_i").select(
            pl.col("timestamp_ms"), pl.lit(0).alias("_k"), pl.col("_i"),
            pl.col("timestamp_ms").alias("event_time"),
            pl.lit("snapshot").alias("event_type"), pl.col("side"),
            pl.col("price").cast(pl.Float64), pl.col("quantity").cast(pl.Float64),
            pl.lit(None, pl.Int64).alias("first_update_id"),
            pl.col("last_update_id").cast(pl.Int64).alias("final_update_id"),
            pl.lit(None, pl.Int64).alias("prev_final_update_id")))
    if not frames:
        return pl.DataFrame()
    df = pl.concat(frames, how="vertical_relaxed").sort(["timestamp_ms", "_k", "_i"], maintain_order=True)
    # keep event time non-decreasing in apply order (a snapshot's receive time can
    # be a few ms after the exchange time of the update received next)
    return df.with_columns(pl.col("event_time").cum_max()).drop("timestamp_ms", "_k", "_i")


def trade_rows(trades: pl.DataFrame) -> pl.DataFrame:
    if not trades.height:
        return pl.DataFrame()
    ex = pl.col("exchange_ts") if "exchange_ts" in trades.columns else pl.lit(None, pl.Int64)
    return trades.select(
        pl.when(ex > 0).then(ex).otherwise(pl.col("timestamp_ms")).alias("trade_time"),
        pl.col("price").cast(pl.Float64), pl.col("quantity").cast(pl.Float64),
        pl.col("buyer_maker").cast(pl.Boolean).alias("is_buyer_maker"),
        pl.col("trade_id").cast(pl.Int64, strict=False).alias("trade_id"))


def convert_series(args, sid: str) -> dict:
    venue, symbol = sid.split(".", 1)
    asset, vid, vsym = lob_asset(venue, symbol), VENUES[venue], venue_symbol(venue, symbol)
    idx = {t: index_files(args.src, t, venue, asset) for t in ("depth", "snapshots", "trades")}
    stats = {"series": sid, "hours": 0, "book_rows": 0, "trade_rows": 0, "snapshot_msgs": 0, "empty_hours": []}
    for d, h in hours_between(args.start, args.end):
        h0 = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
        depth = read_rows(files_for_hour(idx["depth"], h0), h0,
                          ["timestamp_ms", "exchange_ts", "side", "price", "quantity",
                           "first_update_id", "last_update_id"])
        snaps = read_rows(files_for_hour(idx["snapshots"], h0), h0,
                          ["timestamp_ms", "side", "price", "quantity", "last_update_id"])
        trades = read_rows(files_for_hour(idx["trades"], h0), h0,
                           ["timestamp_ms", "exchange_ts", "price", "quantity", "buyer_maker", "trade_id"])
        book, tr = book_rows(venue, depth, snaps), trade_rows(trades)
        if book.height:
            io.write_parquet(book, local_path(args.dest, vid, "orderbook", vsym, d, h))
        if tr.height:
            io.write_parquet(tr, local_path(args.dest, vid, "trades", vsym, d, h))
        stats["hours"] += 1
        stats["book_rows"] += book.height
        stats["trade_rows"] += tr.height
        stats["snapshot_msgs"] += snaps.select(pl.col("timestamp_ms").n_unique()).item() if snaps.height else 0
        if not book.height or not tr.height:
            stats["empty_hours"].append(f"{d} {h:02d}:00 ({'no book' if not book.height else 'no trades'})")
    print(f"[ok] {sid}: {stats['hours']} hours, {stats['book_rows']:,} book rows, "
          f"{stats['trade_rows']:,} trades, {stats['snapshot_msgs']} snapshots, "
          f"{len(stats['empty_hours'])} hours missing book or trades", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="gs://crypto-lob-stream-2026-v2")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026, 12, 7))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 13))
    ap.add_argument("--series", nargs="*", default=SERIES)
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        stats = list(pool.map(lambda s: convert_series(args, s), args.series))
    out = REPO / "docs" / "results" / "source_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / "conversion.json").write_text(json.dumps({"src": args.src, "dest": args.dest,
                                                     "start": str(args.start), "end": str(args.end),
                                                     "series": stats}, indent=1))
    print(f"wrote {out / 'conversion.json'}")


if __name__ == "__main__":
    main()
