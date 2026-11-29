"""Synthetic data for tests: fast, deterministic, no GCS needed."""

from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def make_trades(hours: float = 12, seed: int = 0, stress_windows=((4.0, 4.5), (9.0, 9.4)),
                price0: float = 100.0) -> pl.DataFrame:
    """~1 trade/s random walk. Inside stress windows returns are 6x larger and trades smaller,
    so ILLIQ and RV jump."""
    rng = np.random.default_rng(seed)
    n = int(hours * 3600)
    gaps = rng.exponential(1.0, n)
    t = np.cumsum(gaps)
    t = t[t < hours * 3600]
    hrs = t / 3600
    stress = np.zeros(len(t), bool)
    for a, b in stress_windows:
        stress |= (hrs >= a) & (hrs < b)
    vol = np.where(stress, 6e-4, 1e-4)
    r = rng.normal(0, vol)
    price = price0 * np.exp(np.cumsum(r))
    qty = rng.lognormal(0, 1, len(t)) * np.where(stress, 0.3, 1.0)
    times = [T0 + timedelta(seconds=float(s)) for s in t]
    return pl.DataFrame({
        "time": times, "price": price, "qty": qty,
        "is_buyer_maker": rng.random(len(t)) < np.where(stress, 0.7, 0.5),
    }).with_columns(pl.col("time").dt.cast_time_unit("us"))


@pytest.fixture(scope="session")
def trades():
    return {a: make_trades(seed=i, price0=p) for i, (a, p) in
            enumerate([("BTCUSDT", 40000.0), ("ETHUSDT", 2000.0), ("SOLUSDT", 100.0)])}


@pytest.fixture(scope="session")
def features(trades):
    from maic.features.build import build_features
    return pl.concat([build_features(tr, a) for a, tr in trades.items()])


def grid(asset: str, n: int, bar_seconds: int = 10, start=T0, **cols) -> pl.DataFrame:
    times = [start + timedelta(seconds=bar_seconds * (i + 1)) for i in range(n)]
    return pl.DataFrame({"time": times, "asset": [asset] * n, **cols}).with_columns(
        pl.col("time").dt.cast_time_unit("us"))
