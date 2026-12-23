"""A small store of 1-minute features + labels with daily thinning, crashes, repeats and an empty book."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from maic import io
from maic.config import EventConfig
from maic.labels.events import stress_labels

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def minute_features(asset: str, days: int = 24, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 1440
    depth = 1e6 * np.exp(rng.normal(0, 0.12, n))
    rv = 1e-4 * np.exp(rng.normal(0, 0.2, n))
    for d in range(days):
        for s in rng.choice(np.arange(60, 1300), 2, replace=False):      # slow thinning, then a collapse
            i = d * 1440 + int(s)
            depth[i:i + 25] *= np.linspace(1, 0.45, 25)
            rv[i:i + 25] *= 1.8
            depth[i + 25:i + 28] *= 0.1
            if d % 2:
                depth[i + 60:i + 63] *= 0.08                              # a repeat inside the cooldown
    depth[(days - 2) * 1440 + 700] = 0.0                                  # one minute with an empty book
    venue, symbol = asset.split(".")
    return pl.DataFrame({
        "time": [T0 + timedelta(minutes=i + 1) for i in range(n)], "asset": asset, "venue": venue, "symbol": symbol,
        "book_depth_1bps_min": depth * 0.5, "book_depth_2bps_min": depth, "book_depth_5bps_min": depth * 2,
        "book_depth_2bps_mean": depth * 1.1, "book_spread_bps_mean": rng.uniform(0.1, 0.2, n),
        "RV_60s": rv, "RV_300s": rv * 2, "intensity_300s": rng.uniform(1, 5, n), "volume": rng.uniform(1, 9, n),
        "ILLIQ_300s": rng.uniform(1, 2, n), "qc_book_valid_frac": np.ones(n),
    }).with_columns(pl.col("time").dt.cast_time_unit("us"))


def write_store(root: str, assets, days: int = 24, events: EventConfig | None = None) -> None:
    for k, a in enumerate(assets):
        f = minute_features(a, days, seed=k)
        io.write_asset_table(f, root, "features", a)
        lab, ev = stress_labels(f, events or EventConfig(), 60, asset=a)
        io.write_asset_table(lab, root, "labels", a)
        io.write_parquet(ev, io.join(root, "events", f"{a}.parquet"))
