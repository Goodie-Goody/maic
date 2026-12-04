from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from maic.evaluate.compare import SortedScore, ap_with_ci, day_blocks, paired_difference


def test_weighted_ap_equals_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(float)
    for s in (rng.random(5000) + y, np.round(rng.random(5000) + y, 1), np.zeros(5000)):
        assert abs(SortedScore(s, y).ap() - average_precision_score(y, s)) < 1e-12


def test_weights_equal_repeating_rows():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.1).astype(float)
    s = np.round(rng.random(400) + y * 0.5, 2)
    w = rng.integers(0, 3, 400).astype(float)
    rep = np.repeat(np.arange(400), w.astype(int))
    assert abs(SortedScore(s, y).ap(w) - average_precision_score(y[rep], s[rep])) < 1e-12


def test_paired_difference_finds_the_better_score():
    rng = np.random.default_rng(2)
    n = 20 * 1440
    t = pl.Series([datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i) for i in range(n)])
    y = (rng.random(n) < 0.03).astype(float)
    good, bad = y + rng.normal(0, 0.7, n), y + rng.normal(0, 3, n)
    b = day_blocks(t)
    assert b.max() == 19
    r = paired_difference(good, bad, y, b, n_boot=100)
    assert r["diff"] > 0 and r["ci_low"] > 0 and r["share_a_better"] > 0.95
    ci = ap_with_ci(good, y, b, n_boot=50)
    assert ci["ci_low"] <= ci["pr_auc"] <= ci["ci_high"]


def test_fast_event_metrics_equal_the_slow_ones():
    from maic.evaluate.metrics import event_metrics_fast
    from maic.evaluate.metrics import event_metrics_reference as event_metrics
    rng = np.random.default_rng(5)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for a in ("x", "y"):
        for i in range(3000):
            if 1000 <= i < 1010 and a == "x":
                continue                                          # a gap in the grid
            rows.append((t0 + timedelta(minutes=i), a, float(rng.random())))
    pred = pl.DataFrame(rows, schema=["time", "asset", "prob"], orient="row").with_columns(
        pl.col("time").dt.cast_time_unit("us"))
    starts = [(t0 + timedelta(minutes=int(m)), a) for a in ("x", "y") for m in rng.integers(0, 3000, 40)]
    ev = pl.DataFrame(starts, schema=["start", "asset"], orient="row").with_columns(
        pl.col("start").dt.cast_time_unit("us"))
    for thr in (0.9, 0.97, 0.995):
        a, b = event_metrics(pred, ev, 30, thr, 0.0, 60), event_metrics_fast(pred, ev, 30, thr, 0.0, 60)
        for k in ("n_events", "events_detected", "n_warnings", "true_warnings", "lead_median_min"):
            assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), (thr, k, a[k], b[k])


def test_block_lengths():
    t = pl.Series([datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=i) for i in range(3 * 1440)])
    assert day_blocks(t).max() == 2
    assert day_blocks(t, 360).max() == 11
    assert day_blocks(t, 4320).max() == 0
