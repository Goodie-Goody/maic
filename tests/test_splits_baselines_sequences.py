"""B1 (embargo in minutes), B2 (persistence within asset), B4 (sequences within asset)."""

from datetime import timedelta

import numpy as np
import polars as pl

from maic.baselines import persistence
from maic.sequences import make_sequences
from maic.splits import make_folds, split
from tests.conftest import T0, grid


def pooled_interleaved(n=200):
    btc = grid("BTCUSDT", n, state=[1] * n, x=np.arange(n, dtype=float))
    eth = grid("ETHUSDT", n, state=[0] * n, x=-np.arange(n, dtype=float))
    return pl.concat([btc, eth]).sort("time")      # how v1 built the pooled test set


def test_embargo_is_measured_in_minutes_for_every_asset():
    df = pooled_interleaved(2000)
    test_start = (T0 + timedelta(hours=4)).isoformat()
    (fold,) = make_folds([(T0.isoformat(), test_start, test_start,
                           (T0 + timedelta(hours=6)).isoformat())], horizon_minutes=30, embargo_minutes=30)
    train, _ = split(df, fold)
    gap = (fold.test_start - train["time"].max()).total_seconds() / 60
    assert gap >= 60                                   # 30 horizon + 30 embargo, for both assets
    assert set(train["asset"].unique()) == {"BTCUSDT", "ETHUSDT"}


def test_persistence_never_compares_different_assets():
    df = pooled_interleaved()
    y = df["state"].to_numpy()
    v1_style = (y[:-1] == y[1:]).mean()                # v1: previous row = other coin
    assert v1_style < 0.1
    p = persistence(df, "state", lag_minutes=10 / 60)  # one 10 s bar earlier, same asset
    ok = p.is_not_null().to_numpy()
    assert (p.to_numpy()[ok] == y[ok]).all()           # true persistence is perfect here


def test_sequences_stay_inside_one_asset_and_skip_gaps():
    df = pooled_interleaved(100).with_columns(pl.lit(1).alias("label"))
    X, y, idx = make_sequences(df, ["x"], "label", seq_len=10, bar_seconds=10)
    assert X.shape == (2 * 91, 10, 1)
    # BTC x is increasing, ETH x is decreasing: a mixed window would be neither
    diffs = np.diff(X[:, :, 0], axis=1)
    assert ((diffs > 0).all(1) | (diffs < 0).all(1)).all()
    gap = df.filter(~((pl.col("asset") == "BTCUSDT") & (pl.col("x") == 50)))
    X2, _, _ = make_sequences(gap, ["x"], "label", seq_len=10, bar_seconds=10)
    assert len(X2) == len(X) - 10                     # windows crossing the hole are dropped
