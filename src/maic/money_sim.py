"""Money simulation: does acting on warnings cut trading costs?

Design (frozen 4 Dec 2026): docs/results/MONEY_SIM_DESIGN.md.

In plain terms:

* Random orders arrive (about one per 15 minutes per series, half buys, half sells).
* Reference policy (TWAP): split each order into 6 equal slices, one every 5 minutes.
* Warning policy: at each slice time, if a warning is on, trade everything that is
  left at once.
* The cost of a slice is how far from the mid it fills on average (bps), found by
  walking the per-second depth bands of the book (half-spread, 1, 2, 5, 10, 25 bps),
  with straight lines between bands.

Everything here is plain numpy / polars so it can be tested on small fake data.
"""

from __future__ import annotations

import zlib
from datetime import datetime, timedelta

import numpy as np
import polars as pl

BANDS = (1, 2, 5, 10, 25)
N_SLICES = 6
SLICE_MINUTES = 5


# ----------------------------------------------------------------------------- cost
def walk_cost_bps(q: np.ndarray, half_spread: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Average fill distance from the mid (bps) for a market order of ``q`` USDT.

    ``depth``: (n, 5) money (USDT) within 1, 2, 5, 10, 25 bps of the mid on the side
    the order takes. The depth curve D(x) runs through (half_spread, 0) and
    (max(k, half_spread), depth_k); NaN bands (beyond the known book) end the curve.
    Returns NaN when the order does not fit in the known book; 0 for q <= 0.
    """
    q = np.asarray(q, float)
    h = np.asarray(half_spread, float)
    d = np.asarray(depth, float)
    n = len(q)
    x = np.column_stack([h] + [np.maximum(k, h) for k in BANDS])            # (n, 6) distances
    D = np.column_stack([np.zeros(n), d])                                    # (n, 6) cumulative money
    D = np.where(np.isnan(D), np.nan, np.fmax.accumulate(np.nan_to_num(D, nan=-1.0), axis=1))
    D[:, 0] = 0.0
    reach = np.where(np.isnan(D), -np.inf, D).max(axis=1)                    # money in the known book
    area = np.zeros(n)
    for j in range(1, D.shape[1]):
        lo, hi = D[:, j - 1], D[:, j]
        seg = hi - lo
        ok = np.isfinite(seg) & (seg > 0)
        filled = np.where(ok, np.clip(q - lo, 0, np.where(ok, seg, 0)), 0.0)
        x_end = x[:, j - 1] + (x[:, j] - x[:, j - 1]) * np.where(ok, filled / np.where(ok, seg, 1), 0)
        area += filled * (x[:, j - 1] + x_end) / 2
    out = np.where(q > 0, area / np.where(q > 0, q, 1), 0.0)
    bad = (q > reach + 1e-9) | ~np.isfinite(h)
    return np.where(bad, np.nan, out)


# ----------------------------------------------------------------------------- orders
def make_orders(asset: str, windows: list[tuple[int, datetime, datetime]], every_minutes: float = 15,
                seed: int = 0) -> pl.DataFrame:
    """Poisson order arrivals inside each test window (fold, start, end), whole seconds,
    with the last slice still inside the window. Same seed -> same orders for every policy."""
    rng = np.random.default_rng([seed, zlib.crc32(asset.encode())])
    last = timedelta(minutes=SLICE_MINUTES * (N_SLICES - 1))
    rows = []
    for fold, start, end in windows:
        span = (end - last - start).total_seconds()
        if span <= 0:
            continue
        n = rng.poisson(span / (every_minutes * 60))
        secs = np.sort(np.floor(rng.uniform(0, span, n)).astype(np.int64))
        sides = np.where(rng.random(n) < 0.5, 1, -1)
        rows.append(pl.DataFrame({"fold": np.full(n, fold), "offset_s": secs, "side": sides})
                    .with_columns((pl.lit(start) + pl.duration(seconds=pl.col("offset_s"))).alias("arrival")))
    if not rows:
        return pl.DataFrame(schema={"asset": pl.Utf8, "order_id": pl.Int64, "fold": pl.Int64,
                                    "arrival": pl.Datetime("us", "UTC"), "side": pl.Int64})
    o = pl.concat(rows).drop("offset_s")
    return o.with_columns(pl.lit(asset).alias("asset"), pl.int_range(pl.len()).alias("order_id"),
                          pl.col("arrival").dt.cast_time_unit("us"))


def slice_table(orders: pl.DataFrame) -> pl.DataFrame:
    """One row per order per slice: order_id, k (0..5), t (slice time)."""
    return (orders.select("order_id", "arrival")
            .join(pl.DataFrame({"k": np.arange(N_SLICES)}), how="cross")
            .with_columns((pl.col("arrival") + pl.duration(minutes=pl.col("k") * SLICE_MINUTES)).alias("t"))
            .drop("arrival").sort("order_id", "k"))


def slice_costs(orders: pl.DataFrame, photos: pl.DataFrame, size: float) -> dict:
    """Join the book photo at each slice second and price every quantity a policy can need.

    Returns arrays of shape (n_orders, 6): ``c1`` cost of one slice (size/6) at slice k,
    ``cdump`` cost of everything left, (6-k)/6 * size, at slice k, and ``mid``.
    ``fit`` marks orders whose book is valid at all 6 slices and where every needed
    quantity fits in the known book (the common set every policy is compared on);
    ``has_book`` marks orders with a valid book at all 6 slices.
    """
    st = slice_table(orders)
    ph = photos.with_columns(pl.col("time").dt.truncate("1s").dt.cast_time_unit("us"))
    j = st.join(ph, left_on="t", right_on="time", how="left").sort("order_id", "k")
    n = orders.height
    side = np.repeat(orders.sort("order_id")["side"].to_numpy(), N_SLICES)
    valid = (j["valid"].fill_null(False) & ~j["crossed"].fill_null(True)).to_numpy()
    mid = j["mid"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    h = j["spread_bps"].cast(pl.Float64).fill_null(np.nan).to_numpy() / 2
    bid = np.column_stack([j[f"bid_{k}"].cast(pl.Float64).fill_null(np.nan).to_numpy() for k in BANDS])
    ask = np.column_stack([j[f"ask_{k}"].cast(pl.Float64).fill_null(np.nan).to_numpy() for k in BANDS])
    depth = np.where((side > 0)[:, None], ask, bid)           # buys take the ask side, sells the bid side
    k = np.tile(np.arange(N_SLICES), n)
    c1 = walk_cost_bps(np.full(len(k), size / N_SLICES), h, depth)
    cd = walk_cost_bps(size * (N_SLICES - k) / N_SLICES, h, depth)
    c1, cd = np.where(valid, c1, np.nan), np.where(valid, cd, np.nan)
    sh = (n, N_SLICES)
    c1, cd, mid, valid = c1.reshape(sh), cd.reshape(sh), mid.reshape(sh), valid.reshape(sh)
    return {"c1": c1, "cdump": cd, "mid": mid, "has_book": valid.all(axis=1),
            "fit": np.isfinite(c1).all(axis=1) & np.isfinite(cd).all(axis=1),
            "twap_fit": np.isfinite(c1).all(axis=1)}


def run_policy(costs: dict, warn: np.ndarray, side: np.ndarray) -> dict:
    """Costs for one policy. ``warn`` (n_orders, 6): warning on at slice k.
    Returns impact cost (bps), implementation shortfall (bps vs arrival mid) and the
    slice where everything left was traded (6 = never)."""
    c1, cd, mid = costs["c1"], costs["cdump"], costs["mid"]
    n = c1.shape[0]
    w = np.asarray(warn, bool)
    kstar = np.where(w.any(axis=1), w.argmax(axis=1), N_SLICES)
    ks = np.arange(N_SLICES)[None, :]
    share = np.where(ks < kstar[:, None], 1.0 / N_SLICES, 0.0)               # weight of each slice
    share[np.arange(n)[kstar < N_SLICES], kstar[kstar < N_SLICES]] = (N_SLICES - kstar[kstar < N_SLICES]) / N_SLICES
    cost = np.where(ks < kstar[:, None], c1, np.where(ks == kstar[:, None], cd, 0.0))
    impact = np.nansum(share * np.where(share > 0, cost, 0.0), axis=1)
    sgn = np.asarray(side, float)[:, None]
    fill = mid * (1 + sgn * cost / 1e4)                                      # buy above mid, sell below
    shortfall = np.nansum(share * np.where(share > 0, sgn * (fill - mid[:, :1]) / mid[:, :1] * 1e4, 0.0), axis=1)
    return {"impact_bps": impact, "shortfall_bps": shortfall, "dump_slice": kstar}


# ----------------------------------------------------------------------------- warnings
def persist(warn: pl.DataFrame, min_minutes: float, bar_seconds: int = 60) -> pl.DataFrame:
    """A warning counts only once it has held ``min_minutes`` (same rule as the reports).
    ``warn``: asset, time, w (bool), one row per scored minute. A gap in the minutes
    restarts the count."""
    k = max(int(round(min_minutes * 60 / bar_seconds)), 1)
    d = warn.sort("asset", "time")
    if k == 1 or d.height == 0:
        return d
    w = d["w"].fill_null(False).to_numpy()
    start = (d.select((pl.col("time").diff().over("asset") != pl.duration(seconds=bar_seconds))
                      .fill_null(True))).to_series().to_numpy()
    i = np.arange(len(w))
    # last "reset" position: a no-warning minute (streak 0 there) or just before a new stretch
    p = np.where(~w, i, np.where(start, i - 1, -10**12))
    streak = i - np.maximum.accumulate(p)
    return d.with_columns(pl.Series("w", w & (streak >= k)))


def warn_at_slices(orders: pl.DataFrame, warn: pl.DataFrame) -> np.ndarray:
    """(n_orders, 6) bool: the latest scored minute at or before each slice time was a warning.
    Minutes with no score count as no warning."""
    st = slice_table(orders).with_columns(pl.lit(orders["asset"][0]).alias("asset")).sort("t")
    w = warn.filter(pl.col("asset") == orders["asset"][0]).select(
        pl.col("time").dt.cast_time_unit("us"), "w").sort("time")
    j = st.join_asof(w, left_on="t", right_on="time", strategy="backward",
                     tolerance=timedelta(minutes=1))
    j = j.sort("order_id", "k")
    return j["w"].fill_null(False).to_numpy().reshape(-1, N_SLICES)


def circular_shift(warn: pl.DataFrame, seed: int = 0) -> pl.DataFrame:
    """Placebo: shift each (asset, fold) warning sequence by a random offset. Keeps the share of
    time in warning and the length of warning spells, breaks any link to the book."""
    rng = np.random.default_rng(seed)
    parts = []
    for (asset, fold), g in warn.sort("asset", "fold", "time").group_by(["asset", "fold"], maintain_order=True):
        w = g["w"].to_numpy()
        off = int(rng.integers(1, len(w))) if len(w) > 1 else 0
        parts.append(g.with_columns(pl.Series("w", np.roll(w, off))))
    return pl.concat(parts)


def budget_flags(d: pl.DataFrame, scorer: str, pct: float) -> pl.Series:
    """Top ``pct``% of scored minutes in each test month (ties at random), as in 05_report."""
    x = pl.col(scorer).cast(pl.Float64).fill_nan(None)
    return d.select(((x.rank("random", descending=True, seed=0).over("fold")
                      <= (x.count().over("fold") * pct / 100).ceil()).fill_null(False)).alias("w"))["w"]


def foresight(minutes: pl.DataFrame, events: pl.DataFrame, horizon_minutes: int) -> pl.DataFrame:
    """Perfect warning: on at minute T when a clean event starts in (T, T + horizon]."""
    parts = []
    for asset, g in minutes.sort("asset", "time").group_by("asset", maintain_order=True):
        a = asset[0] if isinstance(asset, tuple) else asset
        st = np.sort(events.filter(pl.col("asset") == a)["start"].dt.cast_time_unit("us")
                     .dt.epoch("us").to_numpy())
        t = g["time"].dt.cast_time_unit("us").dt.epoch("us").to_numpy()
        hi = np.searchsorted(st, t + horizon_minutes * 60_000_000, side="right")
        lo = np.searchsorted(st, t, side="right")
        parts.append(g.select("asset", "time").with_columns(pl.Series("w", hi > lo)))
    return pl.concat(parts)


# ----------------------------------------------------------------------------- bootstrap
def boot_mean(values: np.ndarray, days: np.ndarray, W: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% interval with whole days resampled (W: n_boot x n_days counts)."""
    ok = np.isfinite(values)
    if not ok.any():
        return (np.nan, np.nan, np.nan)
    s = np.bincount(days[ok], values[ok], minlength=W.shape[1])
    c = np.bincount(days[ok], minlength=W.shape[1]).astype(float)
    est = s.sum() / c.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (W @ s) / (W @ c)
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def boot_matrix(n_days: int, n_boot: int = 500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
                     for _ in range(n_boot)]).astype(float)


# ============================================================================ round 2
# Exploratory (decided 5 Dec 2026, after round 1): other reactions to a warning, and a simple
# book-refill rule so that trading faster is not free. All on a 1-minute grid, 0..60 min after arrival.
HORIZON_MIN = 60
REACTIONS = ("dump", "speed", "bump2", "pause")


def offset_table(orders: pl.DataFrame, offsets=range(HORIZON_MIN + 1)) -> pl.DataFrame:
    return (orders.select("order_id", "arrival")
            .join(pl.DataFrame({"m": np.asarray(list(offsets))}), how="cross")
            .with_columns((pl.col("arrival") + pl.duration(minutes=pl.col("m"))).alias("t"))
            .drop("arrival").sort("order_id", "m"))


def warn_at_offsets(orders: pl.DataFrame, warn: pl.DataFrame, offsets=range(HORIZON_MIN + 1)) -> np.ndarray:
    """(n_orders, len(offsets)) bool: latest finished minute at or before arrival + m min warned."""
    off = list(offsets)
    st = offset_table(orders, off).sort("t")
    w = warn.filter(pl.col("asset") == orders["asset"][0]).select(
        pl.col("time").dt.cast_time_unit("us"), "w").sort("time")
    j = st.join_asof(w, left_on="t", right_on="time", strategy="backward", tolerance=timedelta(minutes=1))
    return j.sort("order_id", "m")["w"].fill_null(False).to_numpy().reshape(-1, len(off))


def minute_book(orders: pl.DataFrame, photos: pl.DataFrame) -> dict:
    """Book at arrival + 0..60 min for each order, on the side the order takes."""
    st = offset_table(orders)
    ph = photos.with_columns(pl.col("time").dt.truncate("1s").dt.cast_time_unit("us"))
    j = st.join(ph, left_on="t", right_on="time", how="left").sort("order_id", "m")
    n, M = orders.height, HORIZON_MIN + 1
    side = np.repeat(orders.sort("order_id")["side"].to_numpy(), M)
    f = lambda c: j[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
    bid = np.column_stack([f(f"bid_{k}") for k in BANDS])
    ask = np.column_stack([f(f"ask_{k}") for k in BANDS])
    valid = (j["valid"].fill_null(False) & ~j["crossed"].fill_null(True)).to_numpy()
    return {"h": (f("spread_bps") / 2).reshape(n, M), "mid": f("mid").reshape(n, M),
            "depth": np.where((side > 0)[:, None], ask, bid).reshape(n, M, len(BANDS)),
            "valid": valid.reshape(n, M)}


def schedule(reaction: str, warn: np.ndarray) -> np.ndarray:
    """Share of the order traded at each minute 0..60 (rows sum to 1).

    twap   6 equal slices at 0, 5, ..., 25 (reaction ignored when warn is all False)
    dump   at the first warned slice, trade everything left
    speed  at the first warned slice, the remaining slices go one per MINUTE (same size)
    bump2  at each warned slice trade two slices' worth instead of one (finishes early)
    pause  skip warned slices and keep the 5-minute pace; whatever is left at 60 min is traded then
    """
    n, M = warn.shape
    q = np.zeros((n, M))
    rem = np.full(n, float(N_SLICES))                       # slices still to trade
    s = 1.0 / N_SLICES
    if reaction in ("dump", "speed", "bump2"):
        trig = np.zeros(n, bool)
        for k in range(N_SLICES):
            m = SLICE_MINUTES * k
            act = rem > 0
            w = warn[:, m] & act & ~trig
            if reaction == "dump":
                q[w, m] += rem[w] * s
                rem[w] = 0
            elif reaction == "speed":
                for j in np.flatnonzero(w):
                    r = int(rem[j])
                    q[j, m:m + r] += s
                rem[w] = 0
            else:                                           # bump2: every warned slot doubles
                w = warn[:, m] & act
                take = np.where(w, np.minimum(2, rem), np.minimum(1, rem))
                q[act, m] += take[act] * s
                rem -= np.where(act, take, 0)
                continue
            trig |= w
            plain = act & ~w
            q[plain, m] += s
            rem[plain] -= 1
    elif reaction == "pause":
        for m in range(0, M, SLICE_MINUTES):
            act = rem > 0
            if m == M - 1 or m + SLICE_MINUTES >= M:        # last slot: trade what is left
                q[act, m] += rem[act] * s
                rem[act] = 0
                break
            go = act & ~warn[:, m]
            q[go, m] += s
            rem[go] -= 1
    else:
        raise ValueError(reaction)
    return q


def resilient_cost(share: np.ndarray, size: float, book: dict, tau_min: float) -> dict:
    """Cost of a schedule when our own fills use up the book and it refills with time constant
    ``tau_min`` minutes (0 = instant refill, round 1's assumption). At minute m we have used
    R = sum over earlier fills q' * exp(-(m - m') / tau); a fill of q then walks the book from R
    to R + q, so its average distance is (A(R + q) - A(R)) / q with A(Q) = Q * walk_cost(Q)."""
    n, M = share.shape
    used = np.zeros(n)
    impact = np.zeros(n)
    ok = np.ones(n, bool)
    last = np.zeros(n)                                       # minute of the previous fill
    decay_tau = max(tau_min, 1e-9)
    for m in range(M):
        q = share[:, m] * size
        has = q > 0
        if not has.any():
            continue
        idx = np.flatnonzero(has)
        R = used[idx] * np.exp(-(m - last[idx]) / decay_tau) if tau_min > 0 else np.zeros(len(idx))
        h, d = book["h"][idx, m], book["depth"][idx, m]
        top = R + q[idx]
        a_top = top * walk_cost_bps(top, h, d)
        a_r = np.where(R > 0, R * walk_cost_bps(np.where(R > 0, R, 1.0), h, d), 0.0)
        c = (a_top - a_r) / q[idx]
        good = np.isfinite(c) & book["valid"][idx, m]
        ok[idx[~good]] = False
        impact[idx] += np.where(good, c, 0) * share[idx, m]
        used[idx], last[idx] = top, m
    return {"impact_bps": np.where(ok, impact, np.nan), "fit": ok}
