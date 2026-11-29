"""Labels: causal thresholds, correct onset target, and why Viterbi is look-ahead."""

from datetime import timedelta

import numpy as np
import polars as pl

from maic.config import EventConfig
from maic.labels.events import build_event_labels, causal_threshold, onset_target
from maic.labels.hmm import decode, fit_hmm
from tests.conftest import T0, grid


def test_threshold_uses_only_the_past():
    times = np.array([np.datetime64("2024-01-01T00:00:00") + np.timedelta64(10 * i, "s") for i in range(5000)])
    v = np.random.default_rng(0).normal(size=5000)
    thr = causal_threshold(times, v, 0.99, lookback_minutes=120, refresh_minutes=10, min_history=50)
    v2 = v.copy()
    v2[3000:] += 100                      # change the future
    thr2 = causal_threshold(times, v2, 0.99, lookback_minutes=120, refresh_minutes=10, min_history=50)
    assert np.allclose(thr[:3000], thr2[:3000], equal_nan=True)


def test_onset_target_by_hand():
    rows = grid("BTC", 12, bar_seconds=60, in_event=[False] * 12)
    start = rows["time"][6]
    events = pl.DataFrame({"asset": ["BTC"], "start": [start], "end": [start + timedelta(minutes=2)],
                           "duration_s": [120.0]}).with_columns(
        pl.col("start", "end").dt.cast_time_unit("us"))
    out = onset_target(rows.with_columns(pl.Series("in_event", [False] * 6 + [True, True] + [False] * 4)),
                       events, horizon_minutes=3)
    tgt = out["target"].to_list()
    # rows 3,4,5 are 3,2,1 minutes before the start -> 1; row 2 is 4 minutes before -> 0
    assert tgt[:6] == [0, 0, 0, 1, 1, 1]
    assert tgt[6] is None and tgt[7] is None          # inside the event: no onset to forecast
    assert tgt[-3:] == [None, None, None]             # horizon runs past the data


def test_event_pipeline_finds_injected_stress(features):
    cfg = EventConfig(measure="RV_300s", direction="above", quantile=0.95, lookback_minutes=180,
                      min_duration_minutes=2, cooldown_minutes=30, horizon_minutes=15)
    labels, events = build_event_labels(features, cfg, bar_seconds=10, refresh_minutes=10)
    assert events.height >= 3            # stress at hour 4 and 9 for each asset (first lacks history)
    hours = events.select(((pl.col("start") - pl.lit(T0)).dt.total_minutes() / 60).alias("h"))["h"]
    assert ((hours > 8.9) & (hours < 9.5)).sum() >= 3   # hour-9 stress found in all three assets
    assert set(labels.columns) >= {"time", "asset", "target"}


def test_viterbi_uses_future_but_filter_does_not(features):
    df = features.filter(pl.col("asset") == "BTCUSDT").drop_nulls(["RV_300s", "Kyle_lambda_300s"])
    fitted = fit_hmm(df.head(2000), n_seeds=1, n_iter=20)
    cut = 1200
    full = df.head(2500)
    part = df.head(cut)
    f_full = decode(fitted, full, "filter")["regime"].to_numpy()[:cut]
    f_part = decode(fitted, part, "filter")["regime"].to_numpy()
    assert (f_full == f_part).all()     # filter at t ignores data after t
    v_full = decode(fitted, full, "viterbi")["regime"].to_numpy()[:cut]
    v_part = decode(fitted, part, "viterbi")["regime"].to_numpy()
    # Viterbi may change past labels when future data arrives (look-ahead). Not asserted to
    # differ on every sample, but it is allowed to; the filter is not.
    assert v_full.shape == v_part.shape
