"""Fake CryptoHFTData files (same column names and string types as the real ones)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

ROOT_T0 = datetime(2025, 7, 1, tzinfo=timezone.utc)


def ms(t: datetime) -> int:
    return int(t.timestamp() * 1000)


def raw_trades_hour(hour_start: datetime, seed: int = 0, price0: float = 100.0, n: int = 1800) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.uniform(0, 3600, n))
    price = price0 * np.exp(np.cumsum(rng.normal(0, 2e-4, n)))
    times = [ms(hour_start + timedelta(seconds=float(s))) for s in secs]
    return pl.DataFrame({
        "received_time": [t * 1_000_000 for t in times],
        "event_time": times, "symbol": ["BTCUSDT"] * n,
        "trade_id": np.arange(n) + seed * 10_000,
        "price": [f"{p:.4f}" for p in price],
        "quantity": [f"{q:.6f}" for q in rng.lognormal(0, 1, n)],
        "trade_time": times,
        "is_buyer_maker": rng.random(n) < 0.5,
        "order_type": ["MARKET"] * n,
    })


def raw_book_hour(hour_start: datetime, first_id: int = 1, mid: float = 100.0, n_updates: int = 3600,
                  levels: int = 20, tick: float = 0.01, qty: float = 5.0, seed: int = 0) -> pl.DataFrame:
    """Snapshot at the hour start, then one single-level update per second with sequential ids."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = ms(hour_start)
    for i in range(levels):
        for side, p in (("bid", mid - tick * (i + 1)), ("ask", mid + tick * (i + 1))):
            rows.append(dict(event_time=t0, event_type="snapshot", side=side, price=f"{p:.2f}",
                             quantity=f"{qty:.4f}", first_update_id=None, final_update_id=first_id - 1,
                             prev_final_update_id=None))
    uid = first_id
    for k in range(n_updates):
        t = t0 + 500 + 1000 * k
        side = "bid" if rng.random() < 0.5 else "ask"
        lvl = int(rng.integers(1, levels + 1))
        p = mid - tick * lvl if side == "bid" else mid + tick * lvl
        rows.append(dict(event_time=t, event_type="update", side=side, price=f"{p:.2f}",
                         quantity=f"{qty * rng.uniform(0.5, 1.5):.4f}", first_update_id=uid,
                         final_update_id=uid, prev_final_update_id=None))
        uid += 1
    df = pl.DataFrame(rows, schema_overrides={"first_update_id": pl.Int64, "final_update_id": pl.Int64,
                                              "prev_final_update_id": pl.Int64})
    return df.with_columns((pl.col("event_time") * 1_000_000).alias("received_time"),
                           pl.lit("BTCUSDT").alias("symbol"))


def book_rows(rows):
    """Hand-written normalised book rows: (seconds, type, side, price, qty, first, final)."""
    t0 = ROOT_T0
    return pl.DataFrame({
        "time": [t0 + timedelta(seconds=r[0]) for r in rows],
        "event_type": [r[1] for r in rows], "side": [r[2] for r in rows],
        "price": [float(r[3]) for r in rows], "qty": [float(r[4]) for r in rows],
        "first_update_id": [r[5] for r in rows], "final_update_id": [r[6] for r in rows],
        "prev_final_update_id": [None] * len(rows),
    }, schema_overrides={"first_update_id": pl.Int64, "final_update_id": pl.Int64,
                         "prev_final_update_id": pl.Int64}).with_columns(
        pl.col("time").dt.cast_time_unit("us"))
