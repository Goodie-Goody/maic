"""Does a self-healed order book match the truth?  (evidence for the paper)

Uses a period with hourly snapshots (Sep-Nov 2026), where the true book is
known, and replays it twice:

  truth : every snapshot used, strict rules (the book we trust)
  test  : only the FIRST snapshot used (like 2025, when snapshots were rare),
          plus one update message deliberately deleted every --loss-every
          minutes (like a message the recorder missed); the book self-heals
          (--heal-seconds) and repairs crossed books.

Then compares them second by second: depth within 2 bps (the target's
measure), mid price, crossed books. Errors are grouped by how long after a
deleted message the second is, so we can see how fast the book heals and
whether the cooling-off period is long enough.

    .venv/bin/python pipeline/validate_healing.py binance BTCUSDT 2026-10-05 2026-10-06
    .venv/bin/python pipeline/validate_healing.py bybit BTCUSDT 2026-10-05 2026-10-06 --loss-every 30

Read-only. About 1-3 minutes per day of data.
"""

import argparse
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.data.cryptohftdata import VENUES, local_path, venue_symbol  # noqa: E402
from maic.data.normalize import drop_top_of_book_snapshots, normalize_book  # noqa: E402
from maic.data.series import BOOK_COLS, CHAIN_MODE, SORT_BY_ID  # noqa: E402
from maic.features.book import BookState, replay  # noqa: E402

BUCKETS = [(0, 60), (60, 300), (300, 600), (600, 1800), (1800, 3600), (3600, 10**9)]


def drop_messages(b: pl.DataFrame, every_min: int, rng) -> tuple[pl.DataFrame, list]:
    """Delete one random update message in every `every_min` window."""
    m = b.filter(pl.col("event_type") == "update").select("time", "final_update_id").unique(maintain_order=True)
    if m.is_empty() or every_min <= 0:
        return b, []
    m = m.with_columns((pl.col("time").dt.epoch("s") // (every_min * 60)).alias("w"))
    picks = m.group_by("w").agg(pl.all().sample(1, seed=int(rng.integers(1 << 30)))).explode(["time", "final_update_id"])
    out = b.join(picks.select("time", "final_update_id").with_columns(pl.lit(True).alias("_x")),
                 on=["time", "final_update_id"], how="left", maintain_order="left")
    return out.filter(pl.col("_x").is_null()).drop("_x"), sorted(picks["time"].to_list())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("venue"); ap.add_argument("symbol")
    ap.add_argument("start", type=date.fromisoformat); ap.add_argument("end", type=date.fromisoformat)
    ap.add_argument("--root", default="gs://maic-v2-data/maic_v2")
    ap.add_argument("--loss-every", type=int, default=60, help="minutes between deleted messages (0 = none)")
    ap.add_argument("--heal-seconds", type=float, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    ex = VENUES.get(a.venue, a.venue)
    vsym = venue_symbol(ex, a.symbol)
    chain = CHAIN_MODE.get(a.venue, 0)
    rng = np.random.default_rng(a.seed)
    s_truth, s_test = BookState(), BookState()
    first_snapshot_seen = False
    losses, frames, n_missing = [], [], 0
    d = a.start
    while d <= a.end:
        for h in range(24):
            p = local_path(a.root, ex, "orderbook", vsym, d, h)
            try:
                raw = io.read_parquet(p, BOOK_COLS, only_existing=True)
            except Exception:
                n_missing += 1
                continue
            b, _ = drop_top_of_book_snapshots(normalize_book(raw))
            if a.venue in SORT_BY_ID and b.height:
                b = b.sort("final_update_id", maintain_order=True, nulls_last=True)
            del raw
            hs = datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc)
            win = dict(start=hs + timedelta(seconds=1), end=hs + timedelta(hours=1, seconds=1))
            truth, s_truth = replay(b, 1.0, state=s_truth, chain_mode=chain, **win)
            # test: keep only the very first snapshot, delete messages, self-heal
            if first_snapshot_seen:
                bt = b.filter(pl.col("event_type") != "snapshot")
            else:
                bt = b
                first_snapshot_seen = (b["event_type"] == "snapshot").any()
            bt, lost = drop_messages(bt, a.loss_every, rng)
            losses += lost
            test, s_test = replay(bt, 1.0, state=s_test, chain_mode=chain, heal_seconds=a.heal_seconds,
                                  repair=True, **win)
            keep = ["time", "valid", "mid", "bid_2", "ask_2", "crossed"]
            frames.append(truth.select(keep).join(test.select(keep), on="time", suffix="_test"))
            print(f"{hs:%Y-%m-%d %H}:00  rows {b.height:>9,}  test gaps {s_test.n_gaps}  heals {s_test.n_heals}  "
                  f"repairs {s_test.n_repairs}", flush=True)
        d += timedelta(days=1)

    if n_missing:
        print(f"({n_missing} hour files missing, skipped)")
    df = pl.concat(frames)
    lt = pl.Series("loss", losses, dtype=df.schema["time"]).sort() if losses else None
    if lt is not None and lt.len():
        df = df.sort("time").join_asof(pl.DataFrame({"loss": lt}).with_columns(pl.col("loss").alias("time")),
                                       on="time", strategy="backward")
        df = df.with_columns(((pl.col("time") - pl.col("loss")).dt.total_seconds()).alias("since_loss_s"))
    else:
        df = df.with_columns(pl.lit(None, pl.Float64).alias("since_loss_s"))
    df = df.with_columns(
        (pl.col("bid_2") + pl.col("ask_2")).alias("d2"),
        (pl.col("bid_2_test") + pl.col("ask_2_test")).alias("d2_test"))
    both = df.filter(pl.col("valid") & pl.col("valid_test") & pl.col("d2").is_not_null() & pl.col("d2_test").is_not_null())
    both = both.with_columns(((pl.col("d2_test") - pl.col("d2")).abs() / pl.col("d2")).alias("depth_err"),
                             ((pl.col("mid_test") - pl.col("mid")).abs() / pl.col("mid") * 1e4).alias("mid_err_bps"))
    print()
    print(f"{a.venue} {a.symbol} {a.start}..{a.end}: {df.height:,} seconds, {len(losses)} deleted messages, "
          f"self-heal {a.heal_seconds:.0f}s")
    print(f"truth valid {df['valid'].mean():.3f} | test valid {df['valid_test'].mean():.3f} | "
          f"test crossed {df['crossed_test'].drop_nulls().mean() if df['crossed_test'].drop_nulls().len() else 0:.4f}")
    rows = []
    for lo, hi in BUCKETS:
        g = both.filter((pl.col("since_loss_s") >= lo) & (pl.col("since_loss_s") < hi)) \
            if both["since_loss_s"].null_count() < both.height else both
        if g.is_empty():
            continue
        e = g["depth_err"]
        rows.append({"since lost msg": f"{lo // 60}-{hi // 60 if hi < 10**9 else '...'} min", "seconds": g.height,
                     "depth2 err median": round(float(e.median()), 4), "depth2 err p95": round(float(e.quantile(0.95)), 4),
                     "within 1%": round(float((e <= 0.01).mean()), 3), "within 5%": round(float((e <= 0.05).mean()), 3),
                     "mid err p99 bps": round(float(g["mid_err_bps"].quantile(0.99)), 3)})
        if both["since_loss_s"].null_count() == both.height:
            break
    pl.Config.set_tbl_width_chars(140)
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
