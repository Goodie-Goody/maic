"""When does each series' order book carry snapshots and sequence links?

For every series and month, reads 3 hours of the 15th (00:00, 08:00, 16:00)
and reports: snapshot messages, share of updates with a 'previous id' link,
and whether order_count exists. Read-only; ~5 minutes.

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


def check(root, sid, d):
    venue, symbol = sid.split(".")
    ex = VENUES[venue]
    snaps, linked, upd, oc, found = 0, 0, 0, False, 0
    for h in (0, 8, 16):
        p = local_path(root, ex, "orderbook", venue_symbol(ex, symbol), d, h)
        try:
            df = io.read_parquet(p)
        except Exception:
            continue
        found += 1
        oc = oc or "order_count" in df.columns
        m = df.unique(["event_time", "event_type", "final_update_id"], maintain_order=True)
        snaps += m.filter(pl.col("event_type") == "snapshot").height
        u = m.filter(pl.col("event_type") != "snapshot")
        upd += u.height
        if "prev_final_update_id" in u.columns:
            linked += u["prev_final_update_id"].is_not_null().sum()
    return {"series": sid, "month": d.strftime("%Y-%m"), "hours_read": found, "snapshot_msgs": snaps,
            "linked_share": round(linked / upd, 3) if upd else None, "order_count": oc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="gs://maic-v2-data/maic_v2")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--day", type=int, default=15)
    a = ap.parse_args()
    days = [date(int(ym[:4]), int(ym[5:]), a.day) for _, _, ym in months_between(date(2025, 7, 1), date(2026, 11, 28))]
    days = [date(2025, 6, 29)] + days
    jobs = [(sid, d) for sid in (a.only or SERIES) for d in days]
    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(lambda j: check(a.root, *j), jobs))
    df = pl.DataFrame(rows)
    pl.Config.set_tbl_rows(400); pl.Config.set_tbl_width_chars(120)
    wide = df.with_columns(pl.format("{} {}", pl.col("snapshot_msgs"), pl.col("linked_share")).alias("cell")) \
        .pivot(on="series", index="month", values="cell").sort("month")
    print("cell = snapshot messages in 3 hours, then share of updates linked to the previous one")
    print(wide)
    first = df.filter(pl.col("snapshot_msgs") > 0).group_by("series").agg(pl.col("month").min().alias("first_month_with_snapshots"))
    print(first.sort("series"))


if __name__ == "__main__":
    main()
