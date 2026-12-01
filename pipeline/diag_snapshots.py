"""When does each series' order book carry snapshots and sequence links?

For every series and month, reads all 24 hours of one day (the 15th) and
reports: snapshot messages that day, and the share of update messages whose
ids chain onto the previous message (by prev id, first id = last+1, or
final id = last+1) — i.e. whether a dropped message could be detected.
Read-only; ~10-20 minutes; first results after a minute or two
(each step reads a whole day).

    .venv/bin/python pipeline/diag_snapshots.py [--only okx.SOLUSDT ...] [--day 15]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.data.cryptohftdata import VENUES, local_path, venue_symbol  # noqa: E402
from maic.data.feature_jobs import months_between  # noqa: E402

SERIES = [f"{v}.{s}" for v in ("binance", "bybit", "okx") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]


COLS = ["event_time", "event_type", "first_update_id", "final_update_id", "prev_final_update_id"]


def check(root, sid, d):
    venue, symbol = sid.split(".")
    ex = VENUES[venue]
    frames = []
    for h in range(24):
        p = local_path(root, ex, "orderbook", venue_symbol(ex, symbol), d, h)
        try:
            df = io.read_parquet(p)
        except Exception:
            continue
        df = df.select([c for c in COLS if c in df.columns])
        # keep one row per message (a message has many price rows): small in memory
        frames.append(df.unique(["event_time", "event_type", "final_update_id"], maintain_order=True))
        del df
    if not frames:
        return {"series": sid, "month": d.strftime("%Y-%m"), "hours_read": 0, "snapshot_msgs": 0, "linked_share": None}
    m = pl.concat(frames, how="diagonal")
    last = pl.col("final_update_id").shift(1)
    m = m.with_columns(
        ((pl.col("prev_final_update_id") == last) if "prev_final_update_id" in m.columns else pl.lit(False))
        .fill_null(False).alias("by_prev"),
        ((pl.col("first_update_id") == last + 1) if "first_update_id" in m.columns else pl.lit(False))
        .fill_null(False).alias("by_first"),
        (pl.col("final_update_id") == last + 1).fill_null(False).alias("by_final"))
    u = m.filter(pl.col("event_type") != "snapshot").slice(1)
    linked = (u["by_prev"] | u["by_first"] | u["by_final"]).sum()
    return {"series": sid, "month": d.strftime("%Y-%m"), "hours_read": len(frames),
            "snapshot_msgs": m.filter(pl.col("event_type") == "snapshot").height,
            "linked_share": round(linked / u.height, 3) if u.height else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="gs://maic-v2-data/maic_v2")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--day", type=int, default=15)
    ap.add_argument("--threads", type=int, default=6, help="parallel reads (each holds one hour in memory)")
    a = ap.parse_args()
    days = [date(int(ym[:4]), int(ym[5:]), a.day) for _, _, ym in months_between(date(2025, 7, 1), date(2026, 11, 28))]
    days = [date(2025, 6, 29)] + days
    jobs = [(sid, d) for sid in (a.only or SERIES) for d in days]
    from concurrent.futures import as_completed
    from rich.progress import (BarColumn, MofNCompleteColumn, Progress, TextColumn,
                               TimeElapsedColumn, TimeRemainingColumn)
    rows = []
    cols = [TextColumn("[bold]scanning days"), BarColumn(), MofNCompleteColumn(),
            TextColumn("· elapsed"), TimeElapsedColumn(), TextColumn("· left"), TimeRemainingColumn(),
            TextColumn("· {task.fields[last]}")]
    with Progress(*cols) as bar, ThreadPoolExecutor(a.threads) as pool:
        task = bar.add_task("scan", total=len(jobs), last="")
        futures = [pool.submit(check, a.root, *j) for j in jobs]
        for f in as_completed(futures):
            r = f.result()
            rows.append(r)
            bar.update(task, advance=1, last=f"{r['series']} {r['month']}")
    df = pl.DataFrame(rows)
    pl.Config.set_tbl_rows(400); pl.Config.set_tbl_width_chars(120)
    wide = df.with_columns(pl.format("{} {}", pl.col("snapshot_msgs"), pl.col("linked_share")).alias("cell")) \
        .pivot(on="series", index="month", values="cell").sort("month")
    print("cell = snapshot messages on that day (24 h), then share of updates chained to the previous message")
    print(wide)
    first = df.filter(pl.col("snapshot_msgs") > 0).group_by("series").agg(pl.col("month").min().alias("first_month_with_snapshots"))
    print(first.sort("series"))


if __name__ == "__main__":
    main()
