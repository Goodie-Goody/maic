"""Compiled (numba) order-book replay: same rules as book.replay_reference,
20-50x faster, so a whole series can be replayed in time order.

Inputs are plain numpy arrays (times in microseconds, ids with -1 for
"missing"); the book lives in numba typed dicts (price -> quantity) that are
carried from one call to the next. Photo outputs are numpy arrays; book.replay
turns them into the same table the reference implementation returns.
"""

from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.typed import Dict

NONE = -1                      # "no id" / "no time" sentinel
SNAPSHOT, UPDATE = 1, 0
BID, ASK = 1, 0


def new_side():
    return Dict.empty(key_type=types.float64, value_type=types.float64)


@njit(cache=True)
def _photo(bids, asks, bands, out_f, out_i, out_valid, out_crossed, j, book_valid, last_snap_t, t):
    """Fill row j of the photo arrays.
    out_f columns: best_bid, best_ask, mid, spread_bps, reach_bps, snapshot_age_s, then bid_k, ask_k per band.
    out_i columns: n_bid_levels, n_ask_levels."""
    nb, na = len(bids), len(asks)
    ok = book_valid and nb > 0 and na > 0
    out_valid[j] = ok
    if not ok:
        return
    bb, bmin = -np.inf, np.inf
    for p in bids:
        if p > bb:
            bb = p
        if p < bmin:
            bmin = p
    ba, amax = np.inf, -np.inf
    for p in asks:
        if p < ba:
            ba = p
        if p > amax:
            amax = p
    mid = (bb + ba) / 2.0
    out_f[j, 0] = bb
    out_f[j, 1] = ba
    out_f[j, 2] = mid
    out_f[j, 3] = (ba - bb) / mid * 1e4
    bid_reach = (mid - bmin) / mid * 1e4
    ask_reach = (amax - mid) / mid * 1e4
    out_f[j, 4] = min(bid_reach, ask_reach)
    out_f[j, 5] = (t - last_snap_t) / 1e6 if last_snap_t != NONE else np.nan
    out_crossed[j] = bb >= ba
    out_i[j, 0] = nb
    out_i[j, 1] = na
    # One pass per side: put each level in the narrowest band that holds it
    # (same comparisons as the reference: p >= mid*(1-k/1e4) for bids), then
    # add up the buckets so band k holds everything within k bps.
    nk = bands.shape[0]
    lo = np.empty(nk)
    hi = np.empty(nk)
    for k in range(nk):
        lo[k] = mid * (1.0 - bands[k] / 1e4)
        hi[k] = mid * (1.0 + bands[k] / 1e4)
    bsum = np.zeros(nk)
    asum = np.zeros(nk)
    for p, q in bids.items():
        if p >= lo[nk - 1]:
            for k in range(nk):            # bands sorted ascending -> lo descending
                if p >= lo[k]:
                    bsum[k] += p * q
                    break
    for p, q in asks.items():
        if p <= hi[nk - 1]:
            for k in range(nk):
                if p <= hi[k]:
                    asum[k] += p * q
                    break
    cb = 0.0
    ca = 0.0
    for k in range(nk):
        cb += bsum[k]
        ca += asum[k]
        out_f[j, 6 + 2 * k] = cb if bid_reach >= bands[k] else np.nan
        out_f[j, 7 + 2 * k] = ca if ask_reach >= bands[k] else np.nan


@njit(cache=True)
def replay_kernel(t, etype, side, price, qty, first, final, prevf,
                  bids, asks, scal, next_t, step, t_end, bands,
                  out_t, out_f, out_i, out_valid, out_crossed):
    """Apply rows in file order, taking a photo at each sample time.

    scal (int64[10]) carries the state between calls:
      0 valid, 1 last_final_id, 2 has_prev_msg, 3 prev_t, 4 prev_etype,
      5 prev_final, 6 skip, 7 n_snapshots, 8 n_gaps, 9 last_snapshot_time
    Returns (number of photos written, next sample time).
    """
    j = 0
    n = t.shape[0]
    for i in range(n):
        ti = t[i]
        while next_t <= ti and next_t < t_end:          # photo uses rows strictly before next_t
            out_t[j] = next_t
            _photo(bids, asks, bands, out_f, out_i, out_valid, out_crossed, j, scal[0] == 1, scal[9], next_t)
            j += 1
            next_t += step
        same = scal[2] == 1 and scal[3] == ti and scal[4] == etype[i] and scal[5] == final[i]
        if not same:                                    # first row of a new message
            scal[6] = 0
            if etype[i] == SNAPSHOT:
                bids.clear()
                asks.clear()
                scal[7] += 1
                scal[0] = 1
                scal[9] = ti
            else:
                last = scal[1]
                if final[i] != NONE and last != NONE and final[i] <= last:
                    scal[6] = 1                         # stale update already covered by the snapshot
                elif scal[0] == 1 and last != NONE:
                    gap = (prevf[i] != NONE and prevf[i] != last) or \
                          (prevf[i] == NONE and first[i] != NONE and first[i] > last + 1)
                    if gap:
                        scal[0] = 0
                        scal[8] += 1
            if final[i] != NONE and scal[6] == 0:
                scal[1] = final[i]
            scal[2] = 1
            scal[3] = ti
            scal[4] = etype[i]
            scal[5] = final[i]
        if scal[6] == 1:
            continue
        if side[i] == BID:
            if qty[i] == 0.0:
                if price[i] in bids:
                    del bids[price[i]]
            else:
                bids[price[i]] = qty[i]
        else:
            if qty[i] == 0.0:
                if price[i] in asks:
                    del asks[price[i]]
            else:
                asks[price[i]] = qty[i]
    while next_t < t_end:
        out_t[j] = next_t
        _photo(bids, asks, bands, out_f, out_i, out_valid, out_crossed, j, scal[0] == 1, scal[9], next_t)
        j += 1
        next_t += step
    return j, next_t
