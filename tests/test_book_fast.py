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


# ---- self-healing, crossed-book repair, Bybit chaining, top-of-book filter ----
from datetime import datetime, timezone

T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def msgs(rows):
    """rows: (seconds, event_type, side, price, qty, final_id) -> normalised book (Bybit-style ids)."""
    return pl.DataFrame({
        "time": [T + timedelta(seconds=r[0]) for r in rows],
        "event_type": [r[1] for r in rows], "side": [r[2] for r in rows],
        "price": [float(r[3]) for r in rows], "qty": [float(r[4]) for r in rows],
        "first_update_id": pl.Series([None] * len(rows), dtype=pl.Int64),
        "final_update_id": [r[5] for r in rows],
        "prev_final_update_id": pl.Series([None] * len(rows), dtype=pl.Int64)})


BASE = [(0, "snapshot", "bid", 99, 1, 10), (0, "snapshot", "ask", 101, 1, 10)]


def test_bybit_gap_strict_vs_healing():
    rows = BASE + [(10, "update", "bid", 98, 2, 11), (20, "update", "bid", 97, 2, 13),   # id 12 lost
                   (30, "update", "ask", 102, 1, 14)]
    b = msgs(rows)
    strict, s1 = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=400), chain_mode=1)
    heal, s2 = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=400), chain_mode=1,
                      heal_seconds=120)
    assert s1.n_gaps == 1 and not s1.valid and not strict.filter(pl.col("time") > T + timedelta(seconds=21))["valid"].any()
    v = dict(zip(heal["time"], heal["valid"]))
    assert v[T + timedelta(seconds=20)] and not v[T + timedelta(seconds=21)]        # gap at 20 s
    assert not v[T + timedelta(seconds=139)] and v[T + timedelta(seconds=140)]      # trusted again 120 s after the gap
    assert s2.n_heals == 1 and s2.valid
    # without chain_mode=1 the reference rule can't see Bybit gaps at all
    _, s3 = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=400))
    assert s3.n_gaps == 0


def test_crossed_book_repair_removes_the_older_level():
    # the delete of bid 100.5 was lost; later the ask moves down to 100 -> crossed
    rows = BASE + [(5, "update", "bid", 100.5, 1, 11), (20, "update", "ask", 100, 1, 13),
                   (21, "update", "ask", 101, 0, 14)]
    b = msgs(rows)
    plain, _ = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=30))
    fixed, st = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=30), repair=True)
    last_plain = plain.filter(pl.col("time") == T + timedelta(seconds=25))
    last_fixed = fixed.filter(pl.col("time") == T + timedelta(seconds=25))
    assert last_plain["crossed"].item() and not last_fixed["crossed"].item()
    assert last_fixed["best_bid"].item() == 99 and last_fixed["best_ask"].item() == 100 and st.n_repairs == 1


def test_top_of_book_snapshots_are_dropped():
    from maic.data.normalize import drop_top_of_book_snapshots
    deep = [(0, "snapshot", "bid", 99 - k * 0.1, 1, 10) for k in range(15)] + \
           [(0, "snapshot", "ask", 101 + k * 0.1, 1, 10) for k in range(15)]
    tob = [(s, "snapshot", side, px, 1, 500 + s) for s in (1, 2, 3) for side, px in (("bid", 99), ("ask", 101))]
    upd = [(1, "update", "bid", 98.5, 3, 11), (2, "update", "ask", 101.5, 3, 12)]
    b = msgs(deep + tob + upd).sort("time", maintain_order=True)
    out, n = drop_top_of_book_snapshots(b)
    assert n == 3 and out.height == b.height - 6
    ph, st = replay(out, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=5), chain_mode=1)
    assert st.n_snapshots == 1 and ph["n_bid_levels"].max() >= 15 and st.n_gaps == 0


def test_streaming_read_drops_top_of_book_like_the_eager_path(tmp_path):
    from maic.data.normalize import drop_top_of_book_snapshots, normalize_book, read_book_file
    rows = []
    for k in range(30):                                            # one deep snapshot (30 rows)
        rows.append((1_000, "snapshot", "bid" if k % 2 else "ask", 100 + (k if k % 2 == 0 else -k), 1, 50))
    for s_ in range(5):                                            # 5 top-of-book pseudo-snapshots
        rows += [(1_001 + s_, "snapshot", "bid", 99, 2, 900 + s_), (1_001 + s_, "snapshot", "ask", 101, 2, 900 + s_)]
    rows += [(1_002, "update", "bid", 98, 3, 51), (1_003, "update", "ask", 102, 0, 52)]
    raw = pl.DataFrame({"event_time": [r[0] * 1000 for r in rows], "event_type": [r[1] for r in rows],
                        "side": [r[2] for r in rows], "price": [str(float(r[3])) for r in rows],
                        "quantity": [str(float(r[4])) for r in rows], "final_update_id": [r[5] for r in rows]})
    p = str(tmp_path / "h.parquet")
    raw.write_parquet(p)
    fast, n = read_book_file(p, drop_tob=True)
    slow, n2 = drop_top_of_book_snapshots(normalize_book(raw))
    assert n == n2 == 5 and fast.equals(slow) and fast.height == 32


def test_near_window_gives_identical_photos_on_a_wide_drifting_book():
    """Far-away levels + a mid that drifts several %: the near-copy photos must equal a full scan."""
    import numpy as np
    rng = np.random.default_rng(3)
    rows, fid, mid = [], 1, 100.0
    for k in range(400):                                   # a deep snapshot, levels out to +-20%
        rows.append((0, "snapshot", "bid", round(mid * (1 - 0.0005 * (k + 1)), 2), 1.0 + k % 7, 1))
        rows.append((0, "snapshot", "ask", round(mid * (1 + 0.0005 * (k + 1)), 2), 1.0 + k % 5, 1))
    for s_ in range(1, 600):
        mid *= 1 + rng.normal(0.0001, 0.0005)              # drifts ~6% over the run (many window refreshes)
        for _ in range(5):
            fid += 1
            side = "bid" if rng.random() < .5 else "ask"
            off = abs(rng.normal(0, 0.004)) + 0.0002
            px = round(mid * (1 - off) if side == "bid" else mid * (1 + off), 2)
            rows.append((s_, "update", side, px, 0.0 if rng.random() < .3 else float(rng.integers(1, 9)), fid))
    b = msgs(rows)
    near, _ = replay(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=600))
    full, _ = replay_reference(b, 1.0, start=T + timedelta(seconds=1), end=T + timedelta(seconds=600))
    assert abs(near["mid"].drop_nulls()[-1] / near["mid"].drop_nulls()[0] - 1) > 0.02   # the mid really drifted
    compare(near, full)                                                                   # every column identical
