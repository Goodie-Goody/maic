"""Part B: liquidity stress from trades alone (Binance spot, 2021-2025, no order book).

Two trade-based stand-ins for "the book got thin", both higher = thinner, per 1-minute bar:

* ``amihud_bps_per_m``: |1-minute log return| in bps per 1 million USDT traded in that minute
  (Amihud's illiquidity ratio at minute scale). Null when nothing traded.
* ``sweep_bps_per_m``: how far aggressive orders walk the price, in bps per 1 million USDT of
  aggressive flow. A "burst" = consecutive trades with the same timestamp and the same aggressor
  side (one market order filling several resting orders). Its move = |log(last/first price)|.
  Summed over the minute's bursts and divided by their USDT. Null when nothing traded. Unlike the
  Amihud ratio it ignores price drift between orders and measures depth consumed by single orders.

Which one is used is decided on the June-December 2025 overlap, where the real order-book target
exists (pipeline/13_partb_proxy_check.py, rule fixed in docs/results/PARTB_DESIGN.md).
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from maic.features.build import regularize_bars, trades_to_bars

PROXIES = ("amihud_bps_per_m", "sweep_bps_per_m")
# Round 2 (exploratory, 6 Dec 2026, chosen after round 1 showed depth events come with trading surges):
SURGE_PROXIES = ("trades_per_min", "usdt_per_min", "one_sided_usdt_per_min")


def burst_bars(trades: pl.DataFrame, bar_seconds: int = 60) -> pl.DataFrame:
    """Per bar (labelled by its END, like trades_to_bars): sweep_bps (sum of burst moves),
    sweep_usdt (USDT in bursts), n_bursts. ``trades`` must be in trade order."""
    t = trades.select("time", "price", "qty", "is_buyer_maker")
    new = (pl.col("time") != pl.col("time").shift(1)) | (pl.col("is_buyer_maker") != pl.col("is_buyer_maker").shift(1))
    b = t.with_columns(new.fill_null(True).cum_sum().alias("burst")).group_by("burst", maintain_order=True).agg(
        pl.col("time").first(),
        (pl.col("price") * pl.col("qty")).sum().alias("usdt"),
        ((pl.col("price").last() / pl.col("price").first()).log().abs() * 1e4).alias("move_bps"))
    out = b.sort("time").group_by_dynamic("time", every=f"{bar_seconds}s", closed="left", label="left").agg(
        pl.col("move_bps").sum().alias("sweep_bps"), pl.col("usdt").sum().alias("sweep_usdt"),
        pl.len().alias("n_bursts"))
    return out.with_columns(pl.col("time") + pl.duration(seconds=bar_seconds))


def day_bars(trades: pl.DataFrame, bar_seconds: int = 60, clip: float = 0.5,
             prev_price: float | None = None) -> pl.DataFrame:
    """Trade bars (same formulas as the main study) + burst sums, for one chunk of trades."""
    bars = trades_to_bars(trades, bar_seconds, clip, prev_price)
    return bars.join(burst_bars(trades, bar_seconds), on="time", how="left")


def regularize(bars: pl.DataFrame, bar_seconds: int = 60) -> pl.DataFrame:
    """Merge chunk bars and fill empty bars: trade sums 0, price carried, burst sums 0."""
    burst = bars.group_by("time").agg(pl.col("sweep_bps").sum(), pl.col("sweep_usdt").sum(),
                                      pl.col("n_bursts").sum())
    reg = regularize_bars(bars.drop("sweep_bps", "sweep_usdt", "n_bursts"), bar_seconds)
    return reg.join(burst, on="time", how="left").with_columns(
        pl.col("sweep_bps").fill_null(0.0), pl.col("sweep_usdt").fill_null(0.0),
        pl.col("n_bursts").fill_null(0).cast(pl.Int64))


def add_proxies(bars: pl.DataFrame) -> pl.DataFrame:
    """The two stand-ins (needs close, quote_volume, sweep_bps, sweep_usdt)."""
    r_bps = (pl.col("close").log().diff().abs() * 1e4)
    return bars.with_columns(
        pl.when(pl.col("quote_volume") > 0).then(r_bps / pl.col("quote_volume") * 1e6)
        .otherwise(None).alias("amihud_bps_per_m"),
        pl.when(pl.col("sweep_usdt") > 0).then(pl.col("sweep_bps") / pl.col("sweep_usdt") * 1e6)
        .otherwise(None).alias("sweep_bps_per_m"))


def add_surge_candidates(bars: pl.DataFrame) -> pl.DataFrame:
    """Round 2 stand-ins, per bar, higher = more surge: trade count, USDT traded, and one-sided
    aggressive USDT |buy - sell| (base qty times the bar close). Null when nothing traded."""
    n = pl.col("n_buy") + pl.col("n_sell")
    return bars.with_columns(
        pl.when(n > 0).then(n.cast(pl.Float64)).otherwise(None).alias("trades_per_min"),
        pl.when(n > 0).then(pl.col("quote_volume")).otherwise(None).alias("usdt_per_min"),
        pl.when(n > 0).then((pl.col("v_buy") - pl.col("v_sell")).abs() * pl.col("close"))
        .otherwise(None).alias("one_sided_usdt_per_min"))


def match_events(real: np.ndarray, proxy: np.ndarray, tol_minutes: float = 5) -> dict:
    """Event-level agreement of start times (numpy datetime64 arrays). A real event is found if a
    proxy event starts within +-tol of it; a proxy event is right if a real one starts within +-tol."""
    real, proxy = np.sort(real), np.sort(proxy)
    tol = np.timedelta64(int(tol_minutes * 60), "s")

    def hit(a, b):
        if len(a) == 0 or len(b) == 0:
            return np.zeros(len(a), bool)
        j = np.searchsorted(b, a)
        lo = np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)]) <= tol
        hi = np.abs(b[np.clip(j, 0, len(b) - 1)] - a) <= tol
        return lo | hi
    rec = hit(real, proxy).mean() if len(real) else np.nan
    prec = hit(proxy, real).mean() if len(proxy) else np.nan
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) > 0 else 0.0
    return {"real_events": len(real), "proxy_events": len(proxy), "recall": float(rec),
            "precision": float(prec), "f1": float(f1)}


def month_range(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def day_starts(ym: str):
    from datetime import datetime, timezone
    y, m = map(int, ym.split("-"))
    d = datetime(y, m, 1, tzinfo=timezone.utc)
    while d.month == m:
        yield d
        d += timedelta(days=1)
