"""Look inside one raw order-book hour: columns, message types, update ids, and
what the replay makes of it. Read-only.

    .venv/bin/python pipeline/diag_book_hour.py okx SOLUSDT 2025-06-29 12
"""
import os
import sys
from datetime import date
from pathlib import Path

os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.data.cryptohftdata import VENUES, local_path, venue_symbol  # noqa: E402
from maic.data.normalize import normalize_book  # noqa: E402
from maic.features.book import replay  # noqa: E402

venue, symbol, day, hour = sys.argv[1], sys.argv[2], date.fromisoformat(sys.argv[3]), int(sys.argv[4])
root = sys.argv[5] if len(sys.argv) > 5 else "gs://maic-v2-data/maic_v2"
ex = VENUES.get(venue, venue)
p = local_path(root, ex, "orderbook", venue_symbol(ex, symbol), day, hour)
raw = io.read_parquet(p)
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(140)
print(p, f"{raw.height:,} rows")
print("columns:", raw.schema)
print(raw.head(3))
if "event_type" in raw.columns:
    print(raw.group_by("event_type").len().sort("len", descending=True))
agg = [pl.len().alias("rows")] + [pl.col(c).first() for c in ("first_update_id", "prev_final_update_id")
                                   if c in raw.columns]
msgs = raw.group_by(["event_time", "event_type", "final_update_id"], maintain_order=True).agg(agg)
print("messages per type (count, median / max rows per message):")
print(msgs.group_by("event_type").agg(pl.len().alias("messages"), pl.col("rows").median().alias("median_rows"),
                                       pl.col("rows").max().alias("max_rows")))
print("first 12 messages in file order:")
print(msgs.head(12))
# where does the chain break? (update messages, file order)
if "first_update_id" in msgs.columns and msgs["first_update_id"].null_count() < msgs.height:
    u = msgs.with_columns(pl.col("final_update_id").shift(1).alias("prev_msg_final"),
                          pl.col("event_type").shift(1).alias("prev_type"))
    brk = u.filter((pl.col("event_type") == "update") & (pl.col("first_update_id") > pl.col("prev_msg_final") + 1))
    back = u.filter((pl.col("event_type") == "update") & (pl.col("final_update_id") <= pl.col("prev_msg_final")))
    print(f"chain breaks (first > previous final + 1): {brk.height:,} of {msgs.height:,} messages; "
          f"going backwards (final <= previous final): {back.height:,}")
    print("first breaks, with the jump size:")
    print(brk.with_columns((pl.col("first_update_id") - pl.col("prev_msg_final") - 1).alias("ids_missing")).head(8))
    print("first backwards messages:")
    print(back.head(6))
for c in ("first_update_id", "final_update_id", "prev_final_update_id"):
    if c in raw.columns:
        print(f"{c}: nulls {raw[c].null_count():,} of {raw.height:,}, min {raw[c].min()}, max {raw[c].max()}")
b = normalize_book(raw)
ph, st = replay(b, 1.0)
print(f"replay: snapshots {st.n_snapshots}, sequence gaps {st.n_gaps}, valid share {ph['valid'].mean():.3f}")
