"""Order-book replay: snapshots, updates, deletes, gaps, causality, depth maths, bars, full series."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from maic import io
from maic.config import FeatureConfig
from maic.data.cryptohftdata import local_path
from maic.data.normalize import normalize_book, normalize_trades, to_datetime_us
from maic.data.quality import compare_sources, quality_report, summarize
from maic.data.series import build_series
from maic.features.book import BookState, photos_to_bars, replay
from maic.features.build import model_feature_columns
from tests.raw_fakes import ROOT_T0, book_rows, raw_book_hour, raw_trades_hour

SNAP = [(0, "snapshot", "bid", 99.0, 2, None, 10), (0, "snapshot", "bid", 98.0, 3, None, 10),
        (0, "snapshot", "ask", 101.0, 1, None, 10), (0, "snapshot", "ask", 102.0, 4, None, 10)]


def photo_at(photos, s):
    return photos.filter(pl.col("time") == ROOT_T0 + timedelta(seconds=s)).row(0, named=True)


def test_snapshot_update_delete_and_causality():
    rows = SNAP + [(2.5, "update", "ask", 101.0, 0, 11, 11),      # best ask removed at 2.5 s
                   (3.0, "update", "bid", 100.0, 5, 12, 12)]       # new best bid at exactly 3 s
    photos, st = replay(normalize_book_rows(rows), 1.0, start=ROOT_T0 + timedelta(seconds=1),
                        end=ROOT_T0 + timedelta(seconds=5))
    p1, p3, p4 = photo_at(photos, 1), photo_at(photos, 3), photo_at(photos, 4)
    assert (p1["best_bid"], p1["best_ask"]) == (99.0, 101.0)
    assert p3["best_ask"] == 102.0 and p3["best_bid"] == 99.0   # 3 s update not yet visible at 3 s
    assert p4["best_bid"] == 100.0
    assert st.n_snapshots == 1 and st.n_gaps == 0


def normalize_book_rows(rows):
    return book_rows(rows)


def test_depth_within_bps_by_hand():
    photos, _ = replay(book_rows(SNAP), 1.0, start=ROOT_T0 + timedelta(seconds=1), end=ROOT_T0 + timedelta(seconds=2))
    p = photos.row(0, named=True)
    assert p["mid"] == 100.0 and p["spread_bps"] == pytest.approx(200.0)
    # within 25 bps of 100 -> [99.75, 100.25]: nothing; within 100 bps (not computed) would include 99/101
    assert p["bid_25"] == 0 and p["ask_25"] == 0
    photos2, _ = replay(book_rows(SNAP), 1.0, start=ROOT_T0 + timedelta(seconds=1),
                        end=ROOT_T0 + timedelta(seconds=2), depth_bps=(150,))
    p2 = photos2.row(0, named=True)
    assert p2["bid_150"] == pytest.approx(99.0 * 2)       # 98.5..: only the 99 level
    assert p2["ask_150"] == pytest.approx(101.0 * 1)


def test_gap_invalidates_until_next_snapshot_and_stale_updates_skipped():
    rows = SNAP + [(1.5, "update", "bid", 99.0, 7, 9, 10),        # stale (<= 10): ignored
                   (2.5, "update", "bid", 99.5, 1, 13, 13),       # jumps from 10 to 13: gap
                   (5.5, "snapshot", "bid", 97.0, 1, None, 20), (5.5, "snapshot", "ask", 103.0, 1, None, 20)]
    photos, st = replay(book_rows(rows), 1.0, start=ROOT_T0 + timedelta(seconds=1),
                        end=ROOT_T0 + timedelta(seconds=7))
    assert photo_at(photos, 2)["best_bid"] == 99.0 and photo_at(photos, 2)["valid"]
    assert not photo_at(photos, 3)["valid"] and not photo_at(photos, 5)["valid"]
    assert photo_at(photos, 6)["valid"] and photo_at(photos, 6)["best_bid"] == 97.0
    assert st.n_gaps == 1 and st.n_snapshots == 2


def test_crossed_book_is_flagged():
    rows = SNAP + [(0.5, "update", "bid", 101.5, 1, 11, 11)]
    photos, _ = replay(book_rows(rows), 1.0, start=ROOT_T0 + timedelta(seconds=1), end=ROOT_T0 + timedelta(seconds=2))
    assert photos.row(0, named=True)["crossed"]


def test_bars_label_by_end_and_take_minimum():
    raw = raw_book_hour(ROOT_T0)
    photos, _ = replay(normalize_book(raw), 1.0, start=ROOT_T0 + timedelta(seconds=1),
                       end=ROOT_T0 + timedelta(hours=1, seconds=1))
    bars = photos_to_bars(photos, 60)
    assert bars.height == 60
    assert bars["time"][0] == ROOT_T0 + timedelta(minutes=1)
    first = photos.filter(pl.col("time") <= ROOT_T0 + timedelta(minutes=1))
    d10 = (first["bid_10"] + first["ask_10"]).min()
    assert bars["book_depth_10bps_min"][0] == pytest.approx(d10)
    assert bars["qc_book_valid_frac"].min() == 1.0


def test_time_unit_detection():
    df = pl.DataFrame({"s": [1_751_328_000], "ms": [1_751_328_000_000], "us": [1_751_328_000_000_000],
                       "ns": [1_751_328_000_000_000_000]})
    out = df.select([to_datetime_us(c).alias(c) for c in df.columns]).row(0)
    assert len(set(out)) == 1 and out[0] == ROOT_T0


def write_fake_store(root, hours=3, skip_book_hour=None):
    d = ROOT_T0.date()
    uid = 1
    for h in range(hours):
        hs = ROOT_T0 + timedelta(hours=h)
        io.write_parquet(raw_trades_hour(hs, seed=h), local_path(root, "binance_spot", "trades", "BTCUSDT", d, h))
        if h != skip_book_hour:
            io.write_parquet(raw_book_hour(hs, first_id=uid, seed=h),
                             local_path(root, "binance_spot", "orderbook", "BTCUSDT", d, h))
        uid += 4000


def test_build_series_end_to_end(tmp_path):
    root = str(tmp_path)
    write_fake_store(root, hours=3, skip_book_hour=1)
    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    feats, stats = build_series(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    assert stats["trade_hours"] == 3 and stats["book_hours"] == 2 and stats["book_hour_breaks"] == 1
    assert feats["asset"][0] == "binance.BTCUSDT"
    assert (feats["time"].diff().drop_nulls().dt.total_seconds() == 60).all()
    hour1 = feats.filter((pl.col("time") > ROOT_T0 + timedelta(hours=1)) & (pl.col("time") <= ROOT_T0 + timedelta(hours=2)))
    assert hour1["book_depth_10bps_min"].null_count() == hour1.height    # no book file -> no book numbers
    cols = model_feature_columns(feats)
    assert "book_depth_10bps_min" in cols and "RV_300s" in cols
    assert not any(c.startswith("qc_") or c == "mid_last" for c in cols)


def test_quality_report_and_compare(tmp_path):
    root = str(tmp_path)
    write_fake_store(root, hours=3, skip_book_hour=1)
    rep = quality_report(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date())
    s = summarize(rep)
    assert s["hours"] == 24 and s["missing_book_hours"] == 22 and s["missing_trade_hours"] == 21
    assert s["book_seq_gaps"] == 0 and s["trades_duplicate_trade_ids"] == 0
    photos, _ = replay(normalize_book(raw_book_hour(ROOT_T0)), 1.0)
    shifted = photos.with_columns(pl.col("mid") * 1.0001)          # 1 bp off everywhere
    cmp = compare_sources(photos, shifted)
    assert cmp["matched_seconds"] == photos.filter(pl.col("valid")).height
    assert cmp["mid_absdiff_bps_median"] == pytest.approx(1.0, rel=1e-3)


def test_reach_tells_how_far_the_book_goes():
    photos, _ = replay(book_rows(SNAP), 1.0, start=ROOT_T0 + timedelta(seconds=1), end=ROOT_T0 + timedelta(seconds=2))
    p = photos.row(0, named=True)
    # bids go down to 98 (200 bps below 100), asks up to 102 (200 bps above): reach = 200 bps
    assert p["reach_bps"] == pytest.approx(200.0)
    assert (p["n_bid_levels"], p["n_ask_levels"]) == (2, 2)


def test_depth_band_left_blank_when_book_does_not_reach_it():
    # book reaches 200 bps: 150 bps band is complete, 300 bps band is not
    photos, _ = replay(book_rows(SNAP), 1.0, start=ROOT_T0 + timedelta(seconds=1),
                       end=ROOT_T0 + timedelta(seconds=2), depth_bps=(150, 300))
    p = photos.row(0, named=True)
    assert p["bid_150"] > 0 and np.isnan(p["bid_300"]) and np.isnan(p["ask_300"])


def test_missing_trade_hour_is_blank_not_zero(tmp_path):
    root = str(tmp_path)
    write_fake_store(root, hours=4)
    # delete trade hour 1: an outage, not a quiet hour
    import os
    os.remove(local_path(root, "binance_spot", "trades", "BTCUSDT", ROOT_T0.date(), 1))
    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    feats, _ = build_series(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    in_gap = feats.filter((pl.col("time") > ROOT_T0 + timedelta(hours=1)) & (pl.col("time") <= ROOT_T0 + timedelta(hours=2)))
    assert in_gap.height == 60 and not in_gap["qc_trades_present"].any()
    assert in_gap["volume"].null_count() == 60 and in_gap["RV_300s"].null_count() == 60
    after = feats.filter(pl.col("time") > ROOT_T0 + timedelta(hours=2)).head(6)
    assert after["qc_trades_present"].all()
    assert after["qc_trades_warm"].to_list() == [False] * 4 + [True, True]   # 300 s window = 5 bars, all after the gap
    assert feats.filter(pl.col("time") <= ROOT_T0 + timedelta(hours=1))["qc_trades_warm"].tail(1).item()


def test_replay_in_slices_matches_whole(monkeypatch):
    from maic.features import book as bk
    b = normalize_book(raw_book_hour(ROOT_T0, n_updates=1200, levels=30))
    monkeypatch.setattr(bk, "CHUNK_ROWS", 10_000_000)
    whole, s1 = bk.replay(b, 1.0)
    monkeypatch.setattr(bk, "CHUNK_ROWS", 7)                 # messages straddle slice edges
    sliced, s2 = bk.replay(b, 1.0)
    assert whole.equals(sliced) and (s1.n_rows, s1.n_snapshots, s1.n_gaps) == (s2.n_rows, s2.n_snapshots, s2.n_gaps)


def test_hour_without_snapshot_gives_empty_book_bars_not_a_crash():
    """Updates only, no snapshot yet: every photo is invalid, bars still have all columns."""
    b = normalize_book(raw_book_hour(ROOT_T0, n_updates=300, levels=10))
    b = b.filter(pl.col("event_type") != "snapshot")
    photos, st = replay(b, 1.0)
    assert not photos["valid"].any() and "bid_1" in photos.columns and photos["bid_1"].dtype == pl.Float64
    bars = photos_to_bars(photos, 60)
    assert bars["qc_book_valid_frac"].max() == 0 and bars["book_depth_2bps_min"].null_count() == bars.height


def test_quarter_hour_pieces_give_the_same_features(tmp_path, monkeypatch):
    from maic.data import series as sr
    root = str(tmp_path)
    write_fake_store(root, hours=3)
    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    whole, _ = build_series(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    monkeypatch.setattr(sr, "BIG_HOUR_ROWS", 10)
    pieces, _ = build_series(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    cols = [c for c in whole.columns if c.startswith(("book_", "qc_book"))]
    assert whole.select(cols).equals(pieces.select(cols))


def test_binance_messages_out_of_order_are_put_back_in_id_order(tmp_path):
    """Binance 2025 files hold whole messages shuffled by a few seconds: sorting by id fixes the chain."""
    root = str(tmp_path)
    write_fake_store(root, hours=2)
    p = local_path(root, "binance_spot", "orderbook", "BTCUSDT", ROOT_T0.date(), 1)
    b = pl.read_parquet(p)
    import random
    snap = b.filter(pl.col("event_type") == "snapshot")
    upd = b.filter(pl.col("event_type") != "snapshot")
    ids = upd["final_update_id"].unique(maintain_order=True).to_list()
    random.Random(1).shuffle(ids)                              # whole messages out of order
    shuffled = pl.concat([snap] + [upd.filter(pl.col("final_update_id") == i) for i in ids])
    assert shuffled.height == b.height
    io.write_parquet(shuffled, p)
    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    _, st = build_series(root, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    assert st["book_gaps"] == 0
