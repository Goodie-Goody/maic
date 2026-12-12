"""pipeline/16_binance_order_check.py: the scan finds displaced messages, and the
compare step rebuilds the book both ways (id-sorted has no chain breaks, stored
order does) and leaves the study's own sort setting unchanged in the parent."""

import importlib.util
import random
from pathlib import Path

import polars as pl

from maic import io
from maic.config import EventConfig, FeatureConfig
from maic.data import series as series_mod
from maic.data.cryptohftdata import local_path
from tests.raw_fakes import ROOT_T0
from tests.test_book import write_fake_store

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("order_check", REPO / "pipeline" / "16_binance_order_check.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)


def _shuffle_hour(root, hour):
    p = local_path(root, "binance_spot", "orderbook", "BTCUSDT", ROOT_T0.date(), hour)
    b = pl.read_parquet(p)
    snap = b.filter(pl.col("event_type") == "snapshot")
    upd = b.filter(pl.col("event_type") != "snapshot")
    ids = upd["final_update_id"].unique(maintain_order=True).to_list()
    random.Random(1).shuffle(ids)
    io.write_parquet(pl.concat([snap] + [upd.filter(pl.col("final_update_id") == i) for i in ids]), p)
    return p


def test_scan_counts_displaced_messages(tmp_path):
    root = str(tmp_path)
    write_fake_store(root, hours=2)
    p_shuf = _shuffle_hour(root, 1)
    p_ok = local_path(root, "binance_spot", "orderbook", "BTCUSDT", ROOT_T0.date(), 0)
    assert oc._scan_one(p_ok)["out_of_order"] == 0
    assert oc._scan_one(p_shuf)["out_of_order"] > 0


def test_compare_rebuilds_both_ways(tmp_path):
    root = str(tmp_path)
    write_fake_store(root, hours=3)
    _shuffle_hour(root, 1)
    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    feat_cfg = {**cfg.__dict__, "windows_s": list(cfg.windows_s)}
    before = set(series_mod.SORT_BY_ID)
    a, sa = oc._build(root, "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), feat_cfg, sort_by_id=True)
    b, sb = oc._build(root, "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), feat_cfg, sort_by_id=False)
    series_mod.SORT_BY_ID = before
    assert sa["book_gaps"] == 0
    assert sb["book_gaps"] > 0                      # stored order breaks the id chain
    assert a.height == b.height and a.height > 0
    ev = oc._events(a, EventConfig(), 60)           # runs on a short series without error
    assert ev.height == 0 or "start" in ev.columns
