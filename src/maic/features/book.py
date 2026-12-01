"""Order-book (L2) reconstruction and book features.

How it works, in plain terms:

1. Replay the venue's book messages in file order. A ``snapshot`` row block
   replaces the whole book; ``update`` rows change one price level
   (quantity 0 = remove the level).
2. If the update IDs jump (a message was lost), the book is marked INVALID
   until the next snapshot arrives. Invalid moments produce no numbers.
3. Every ``sample_seconds`` (default 1 s) take a photo of the book using only
   messages strictly BEFORE that instant (causal).
4. Each bar (default 60 s, ending at time T) summarises the photos taken in
   (T - bar, T]: mean / min / max of spread and depth, last imbalance, and
   the share of photos where the book was valid or crossed.

Depth is measured in QUOTE currency (USDT) within k basis points of the mid
price, so BTC, ETH and SOL are on the same scale. Feeds only carry a limited
number of levels (e.g. 50 on Bybit spot), so each photo also records
``reach_bps``: how far the known book extends from mid. Depth within k bps is
complete only when reach_bps >= k; check this before choosing k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

DEPTH_BPS = (1, 2, 5, 10, 25)


@dataclass
class BookState:
    bids: dict = field(default_factory=dict)
    asks: dict = field(default_factory=dict)
    valid: bool = False
    last_final_id: int | None = None
    n_snapshots: int = 0
    n_gaps: int = 0
    n_rows: int = 0


def photo_schema(depth_bps=DEPTH_BPS) -> dict:
    """Column types of a photo (besides time), so an hour with no valid book
    (e.g. no snapshot yet) still has every column, just empty."""
    sch = {"valid": pl.Boolean, "best_bid": pl.Float64, "best_ask": pl.Float64, "mid": pl.Float64,
           "spread_bps": pl.Float64, "crossed": pl.Boolean, "n_bid_levels": pl.Int64, "n_ask_levels": pl.Int64,
           "reach_bps": pl.Float64}
    for k in depth_bps:
        sch[f"bid_{k}"] = pl.Float64
        sch[f"ask_{k}"] = pl.Float64
    return sch


def _photo(state: BookState, depth_bps=DEPTH_BPS) -> dict:
    out = {"valid": state.valid and bool(state.bids) and bool(state.asks)}
    if not out["valid"]:
        return out                                  # other columns filled as null by replay()
    bp = np.fromiter(state.bids.keys(), float); bq = np.fromiter(state.bids.values(), float)
    ap = np.fromiter(state.asks.keys(), float); aq = np.fromiter(state.asks.values(), float)
    bb, ba = bp.max(), ap.min()
    mid = (bb + ba) / 2
    out.update(best_bid=bb, best_ask=ba, mid=mid, spread_bps=(ba - bb) / mid * 1e4, crossed=bb >= ba)
    # How far the known book reaches from mid on each side. Depth within k bps is
    # only complete when that side reaches k bps; otherwise it is left blank (NaN)
    # instead of silently undercounting (e.g. Bybit spot carries only 50 levels).
    bid_reach = (mid - bp.min()) / mid * 1e4
    ask_reach = (ap.max() - mid) / mid * 1e4
    out.update(n_bid_levels=len(bp), n_ask_levels=len(ap), reach_bps=min(bid_reach, ask_reach))
    for k in depth_bps:
        lo, hi = mid * (1 - k / 1e4), mid * (1 + k / 1e4)
        out[f"bid_{k}"] = float((bp[bp >= lo] * bq[bp >= lo]).sum()) if bid_reach >= k else float("nan")
        out[f"ask_{k}"] = float((ap[ap <= hi] * aq[ap <= hi]).sum()) if ask_reach >= k else float("nan")
    return out


CHUNK_ROWS = 200_000


def replay(book: pl.DataFrame, sample_seconds: float = 1.0, start: datetime | None = None,
           end: datetime | None = None, state: BookState | None = None,
           depth_bps=DEPTH_BPS) -> tuple[pl.DataFrame, BookState]:
    """Replay normalised book rows and return one photo per sample time.

    ``state`` carries the book across hourly files: pass the state returned by
    the previous hour. Sample times are multiples of ``sample_seconds`` in
    [start, end); by default the span of the rows.
    """
    state = state or BookState()
    if book.is_empty() and (start is None or end is None):
        return pl.DataFrame(), state
    step = timedelta(seconds=sample_seconds)
    t0 = start or book["time"][0].replace(microsecond=0) + step
    t_end = end or book["time"][-1] + step

    photos = []
    next_t = t0
    prev_msg = None
    skip = False
    # Work through the rows in slices: Python lists of a whole 2-4 million-row
    # hour cost ~1-2 GB; slices keep memory flat. State carries across slices.
    for chunk in book.iter_slices(n_rows=CHUNK_ROWS):
        times = chunk["time"].to_list()
        etype = chunk["event_type"].to_list(); side = chunk["side"].to_list()
        price = chunk["price"].to_list(); qty = chunk["qty"].to_list()
        first = chunk["first_update_id"].to_list(); final = chunk["final_update_id"].to_list()
        prevf = chunk["prev_final_update_id"].to_list()
        for i, t in enumerate(times):
            while next_t <= t and next_t < t_end:       # photo uses rows strictly before next_t
                photos.append({"time": next_t, **_photo(state, depth_bps)})
                next_t += step
            state.n_rows += 1
            msg = (t, etype[i], final[i])
            if msg != prev_msg:                          # first row of a new message
                skip = False
                if etype[i] == "snapshot":
                    state.bids.clear(); state.asks.clear()
                    state.n_snapshots += 1
                    state.valid = True
                else:
                    last = state.last_final_id
                    if final[i] is not None and last is not None and final[i] <= last:
                        skip = True                      # stale update already covered by the snapshot
                    elif state.valid and last is not None:
                        gap = (prevf[i] is not None and prevf[i] != last) or \
                              (prevf[i] is None and first[i] is not None and first[i] > last + 1)
                        if gap:
                            state.valid = False
                            state.n_gaps += 1
                if final[i] is not None and not skip:
                    state.last_final_id = final[i]
                prev_msg = msg
            if skip:
                continue
            levels = state.bids if side[i] == "bid" else state.asks
            if qty[i] == 0:
                levels.pop(price[i], None)
            else:
                levels[price[i]] = qty[i]
        del times, etype, side, price, qty, first, final, prevf
    while next_t < t_end:
        photos.append({"time": next_t, **_photo(state, depth_bps)})
        next_t += step
    if not photos:
        return pl.DataFrame(), state
    sch = photo_schema(depth_bps)
    df = pl.DataFrame(photos, infer_schema_length=None)
    return df.with_columns([pl.col(c).cast(t) if c in df.columns else pl.lit(None, dtype=t).alias(c)
                            for c, t in sch.items()]), state


def photos_to_bars(photos: pl.DataFrame, bar_seconds: int = 60, depth_bps=DEPTH_BPS) -> pl.DataFrame:
    """Summarise per-second photos into bars labelled by bar END time."""
    p = photos.with_columns(
        [(pl.col(f"bid_{k}") + pl.col(f"ask_{k}")).alias(f"depth_{k}") for k in depth_bps]
        + [((pl.col("bid_2") - pl.col("ask_2")) / (pl.col("bid_2") + pl.col("ask_2"))).alias("imb_2")]
    )
    ok = pl.col("valid")
    v = lambda c: pl.when(ok).then(pl.col(c))  # noqa: E731  only valid photos count
    # qc_* columns are data-quality flags and mid_last is a price level:
    # neither is a model input. Only book_* columns are features.
    aggs = [
        pl.col("valid").cast(pl.Float64).mean().alias("qc_book_valid_frac"),
        v("crossed").cast(pl.Float64).mean().alias("qc_book_crossed_frac"),
        v("spread_bps").mean().alias("book_spread_bps_mean"),
        v("spread_bps").max().alias("book_spread_bps_max"),
        v("spread_bps").drop_nulls().last().alias("book_spread_bps_last"),
        v("imb_2").drop_nans().drop_nulls().last().alias("book_imbalance_2bps_last"),
        v("imb_2").fill_nan(None).mean().alias("book_imbalance_2bps_mean"),
        v("mid").drop_nulls().last().alias("mid_last"),
        v("reach_bps").min().alias("qc_book_reach_bps_min"),
    ]
    for k in depth_bps:
        d = pl.when(ok).then(pl.col(f"depth_{k}").fill_nan(None))   # NaN = band not covered
        aggs += [d.mean().alias(f"book_depth_{k}bps_mean"),
                 d.min().alias(f"book_depth_{k}bps_min"),
                 d.drop_nulls().last().alias(f"book_depth_{k}bps_last"),
                 d.is_not_null().mean().alias(f"qc_book_depth_{k}bps_coverage")]
    # A photo at exactly T belongs to the bar ending at T: shift by 1 µs so
    # group_by_dynamic's left-closed windows give (T - bar, T].
    shifted = p.with_columns((pl.col("time") - timedelta(microseconds=1)).alias("_t"))
    bars = shifted.sort("_t").group_by_dynamic("_t", every=f"{bar_seconds}s", closed="left",
                                               label="left").agg(aggs)
    return bars.with_columns((pl.col("_t") + timedelta(seconds=bar_seconds)).alias("time")).drop("_t")


def book_feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("book_")]
