"""Compiled (numba) order-book replay: same rules as book.replay_reference,
20-50x faster, so a whole series can be replayed in time order.

Inputs are plain numpy arrays (times in microseconds, ids with -1 for
"missing"); the book lives in numba typed dicts (price -> quantity) carried
from one call to the next, plus the time each level was last changed.

Two optional behaviours (off = identical to the reference):

* self-healing (heal_us > 0): a lost message (sequence gap) no longer makes
  the book unusable until the next snapshot. The book keeps being updated;
  photos are marked not valid for ``heal_us`` after the gap, then valid
  again. Rationale: a lost message only touches the few levels it carried,
  and levels near the mid are rewritten every few seconds.
* crossed-book repair (repair=True): a level that should have been deleted
  by a lost message ("phantom") shows up as best bid >= best ask once the
  price moves into it. At each photo, while the book is crossed, the older
  of the two best levels (by last-change time) is removed.

chain_mode says how consecutive messages link (to detect a lost one):
  0 = by previous-id (OKX) or first-id = last + 1 (Binance)  [reference rule]
  1 = final id = last + 1 (Bybit)
"""

from __future__ import annotations

import numpy as np
from numba import njit, types
from numba.typed import Dict

NONE = -1                      # "no id" / "no time" sentinel
SNAPSHOT, UPDATE = 1, 0
BID, ASK = 1, 0
# scal (int64 state vector) slots
(S_VALID, S_LAST, S_HASPREV, S_PREV_T, S_PREV_ET, S_PREV_FINAL, S_SKIP, S_SNAPS, S_GAPS, S_SNAP_T,
 S_HEAL_UNTIL, S_REPAIRS, S_HEALS) = range(13)
N_SCAL = 13


def new_side():
    return Dict.empty(key_type=types.float64, value_type=types.float64)


def new_times():
    return Dict.empty(key_type=types.float64, value_type=types.int64)


@njit(cache=True)
def _best(bids, asks):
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
    return bb, bmin, ba, amax


@njit(cache=True)
def _photo(bids, asks, bids_t, asks_t, bands, out_f, out_i, out_valid, out_crossed, j, scal, t, repair):
    """Fill row j of the photo arrays.
    out_f columns: best_bid, best_ask, mid, spread_bps, reach_bps, snapshot_age_s, then bid_k, ask_k per band.
    out_i columns: n_bid_levels, n_ask_levels."""
    anchored = scal[S_VALID] == 1
    if repair and anchored:
        while len(bids) > 0 and len(asks) > 0:
            bb, bmin, ba, amax = _best(bids, asks)
            if bb < ba:
                break
            tb = bids_t[bb] if bb in bids_t else NONE
            ta = asks_t[ba] if ba in asks_t else NONE
            if tb <= ta:                     # the bid is older: it is the phantom
                del bids[bb]
                if bb in bids_t:
                    del bids_t[bb]
            else:
                del asks[ba]
                if ba in asks_t:
                    del asks_t[ba]
            scal[S_REPAIRS] += 1
    healing = scal[S_HEAL_UNTIL] != NONE and t < scal[S_HEAL_UNTIL]
    nb, na = len(bids), len(asks)
    ok = anchored and not healing and nb > 0 and na > 0
    out_valid[j] = ok
    if not ok:
        return
    bb, bmin, ba, amax = _best(bids, asks)
    mid = (bb + ba) / 2.0
    out_f[j, 0] = bb
    out_f[j, 1] = ba
    out_f[j, 2] = mid
    out_f[j, 3] = (ba - bb) / mid * 1e4
    bid_reach = (mid - bmin) / mid * 1e4
    ask_reach = (amax - mid) / mid * 1e4
    out_f[j, 4] = min(bid_reach, ask_reach)
    out_f[j, 5] = (t - scal[S_SNAP_T]) / 1e6 if scal[S_SNAP_T] != NONE else np.nan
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
                  bids, asks, bids_t, asks_t, scal, next_t, step, t_end, bands,
                  out_t, out_f, out_i, out_valid, out_crossed, heal_us, repair, chain_mode):
    """Apply rows in file order, taking a photo at each sample time.

    scal (int64[N_SCAL]) carries the state between calls (see the S_* slots).
    Returns (number of photos written, next sample time).
    """
    j = 0
    n = t.shape[0]
    for i in range(n):
        ti = t[i]
        while next_t <= ti and next_t < t_end:          # photo uses rows strictly before next_t
            out_t[j] = next_t
            _photo(bids, asks, bids_t, asks_t, bands, out_f, out_i, out_valid, out_crossed, j, scal, next_t, repair)
            j += 1
            next_t += step
        same = scal[S_HASPREV] == 1 and scal[S_PREV_T] == ti and scal[S_PREV_ET] == etype[i] \
            and scal[S_PREV_FINAL] == final[i]
        if not same:                                    # first row of a new message
            scal[S_SKIP] = 0
            if etype[i] == SNAPSHOT:
                bids.clear()
                asks.clear()
                bids_t.clear()
                asks_t.clear()
                scal[S_SNAPS] += 1
                scal[S_VALID] = 1
                scal[S_SNAP_T] = ti
                scal[S_HEAL_UNTIL] = NONE
            else:
                last = scal[S_LAST]
                if final[i] != NONE and last != NONE and final[i] <= last:
                    scal[S_SKIP] = 1                    # stale update already covered by the snapshot
                elif scal[S_VALID] == 1 and last != NONE:
                    if chain_mode == 1:
                        gap = final[i] != NONE and final[i] != last + 1
                    else:
                        gap = (prevf[i] != NONE and prevf[i] != last) or \
                              (prevf[i] == NONE and first[i] != NONE and first[i] > last + 1)
                    if gap:
                        scal[S_GAPS] += 1
                        if heal_us > 0:                 # keep the book, distrust it for a while
                            scal[S_HEAL_UNTIL] = ti + heal_us
                            scal[S_HEALS] += 1
                        else:
                            scal[S_VALID] = 0
            if final[i] != NONE and scal[S_SKIP] == 0:
                scal[S_LAST] = final[i]
            scal[S_HASPREV] = 1
            scal[S_PREV_T] = ti
            scal[S_PREV_ET] = etype[i]
            scal[S_PREV_FINAL] = final[i]
        if scal[S_SKIP] == 1:
            continue
        p = price[i]
        if side[i] == BID:
            if qty[i] == 0.0:
                if p in bids:
                    del bids[p]
                if p in bids_t:
                    del bids_t[p]
            else:
                bids[p] = qty[i]
                bids_t[p] = ti
        else:
            if qty[i] == 0.0:
                if p in asks:
                    del asks[p]
                if p in asks_t:
                    del asks_t[p]
            else:
                asks[p] = qty[i]
                asks_t[p] = ti
    while next_t < t_end:
        out_t[j] = next_t
        _photo(bids, asks, bids_t, asks_t, bands, out_f, out_i, out_valid, out_crossed, j, scal, next_t, repair)
        j += 1
        next_t += step
    return j, next_t
