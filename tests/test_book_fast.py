"""The compiled replay must give exactly what the readable reference gives."""
from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from maic.data.normalize import normalize_book
from maic.features.book import BookState, replay, replay_reference
from tests.raw_fakes import ROOT_T0, raw_book_hour

COMMON = None


def compare(a: pl.DataFrame, b: pl.DataFrame):
    cols = [c for c in b.columns if c != "snapshot_age_s"]
    a, b = a.select(cols), b.select(cols)
    assert a.height == b.height
    for c in cols:
        x, y = a[c], b[c]
        assert x.null_count() == y.null_count(), c
        if x.dtype == pl.Float64:
            xv, yv = x.to_numpy(), y.to_numpy()
            assert np.allclose(xv, yv, equal_nan=True, rtol=1e-12, atol=1e-9), c
        else:
            assert x.to_list() == y.to_list(), c


def hours(n=3, gap_in=None, levels=15, n_updates=900):
    """n hourly books; optionally knock one update out of hour `gap_in` (a lost message)."""
    out, uid = [], 1
    for h in range(n):
        b = normalize_book(raw_book_hour(ROOT_T0 + timedelta(hours=h), first_id=uid, n_updates=n_updates,
                                         levels=levels, seed=h))
        if h > 0:
            b = b.filter(pl.col("event_type") != "snapshot")      # only the first hour has a snapshot
        if h == gap_in:
            ids = b["final_update_id"].unique(maintain_order=True)
            b = b.filter(pl.col("final_update_id") != ids[len(ids) // 2])
        out.append(b)
        uid += 4000
    return out


@pytest.mark.parametrize("gap_in", [None, 1])
def test_fast_matches_reference_across_hours(gap_in):
    s_ref, s_fast = BookState(), BookState()
    for h, b in enumerate(hours(3, gap_in)):
        start = ROOT_T0 + timedelta(hours=h, seconds=1)
        end = start + timedelta(hours=1)
        ref, s_ref = replay_reference(b, 1.0, start=start, end=end, state=s_ref)
        fast, s_fast = replay(b, 1.0, start=start, end=end, state=s_fast)
        compare(fast, ref)
        assert (s_fast.valid, s_fast.last_final_id, s_fast.n_snapshots, s_fast.n_gaps) == \
               (s_ref.valid, s_ref.last_final_id, s_ref.n_snapshots, s_ref.n_gaps)
    if gap_in is not None:
        assert s_fast.n_gaps == 1 and not s_fast.valid


def test_fast_default_span_and_snapshot_age():
    b = hours(1)[0]
    ref, _ = replay_reference(b, 1.0)
    fast, st = replay(b, 1.0)
    compare(fast, ref)
    age = fast.filter(pl.col("valid"))["snapshot_age_s"]
    assert age.min() >= 0 and age.max() <= 3600 and st.last_snapshot_us > 0


def test_fast_with_nothing_but_a_window():
    fast, st = replay(pl.DataFrame(schema={"time": pl.Datetime("us", "UTC"), "event_type": pl.String,
                                           "side": pl.String, "price": pl.Float64, "qty": pl.Float64}),
                      1.0, start=ROOT_T0, end=ROOT_T0 + timedelta(seconds=10))
    assert fast.height == 10 and not fast["valid"].any()
