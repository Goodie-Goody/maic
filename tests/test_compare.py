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
