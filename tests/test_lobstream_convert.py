"""pipeline/17_lobstream_to_raw.py: crypto-lob-stream files converted back into
MAIC's raw format must give the same features as the CryptoHFTData files they
describe (same messages, same frozen pipeline)."""

import importlib.util
from argparse import Namespace
from datetime import timedelta
from pathlib import Path

import polars as pl

from maic import io
from maic.config import FeatureConfig
from maic.data.cryptohftdata import local_path
from maic.data.series import build_series
from tests.raw_fakes import ROOT_T0
from tests.test_book import write_fake_store

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("lobconv", REPO / "pipeline" / "17_lobstream_to_raw.py")
conv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conv)

LAG_MS = 50      # our receive time is a little after the exchange's time


def write_as_lobstream(chft_root, lob_root, hours):
    """Re-express the fake CryptoHFTData hours as crypto-lob-stream files."""
    d = ROOT_T0.date()
    for h in range(hours):
        name = f"{d.isoformat()}-{h:02d}5959.parquet"
        book = pl.read_parquet(local_path(chft_root, "binance_spot", "orderbook", "BTCUSDT", d, h))
        upd = book.filter(pl.col("event_type") == "update")
        snp = book.filter(pl.col("event_type") == "snapshot")
        io.write_parquet(upd.select(
            (pl.col("event_time") + LAG_MS).alias("timestamp_ms"), pl.col("event_time").alias("exchange_ts"),
            pl.lit("binance").alias("exchange"), pl.lit("BTCUSDT").alias("asset"), pl.col("side"),
            pl.col("price").cast(pl.Float64), pl.col("quantity").cast(pl.Float64),
            pl.col("first_update_id"), pl.col("final_update_id").alias("last_update_id")),
            f"{lob_root}/depth/binance/BTCUSDT/{name}")
        io.write_parquet(snp.select(
            (pl.col("event_time") + LAG_MS).alias("timestamp_ms"),
            pl.lit("binance").alias("exchange"), pl.lit("BTCUSDT").alias("asset"), pl.col("side"),
            pl.col("price").cast(pl.Float64), pl.col("quantity").cast(pl.Float64),
            pl.col("final_update_id").alias("last_update_id")),
            f"{lob_root}/snapshots/binance/BTCUSDT/{name}")
        tr = pl.read_parquet(local_path(chft_root, "binance_spot", "trades", "BTCUSDT", d, h))
        io.write_parquet(tr.select(
            (pl.col("trade_time") + LAG_MS).alias("timestamp_ms"), pl.col("trade_time").alias("exchange_ts"),
            pl.lit("binance").alias("exchange"), pl.lit("BTCUSDT").alias("asset"),
            pl.col("trade_id").cast(pl.Int64), pl.col("price").cast(pl.Float64),
            pl.col("quantity").cast(pl.Float64), pl.col("is_buyer_maker").alias("buyer_maker")),
            f"{lob_root}/trades/binance/BTCUSDT/{name}")


def test_round_trip_gives_same_features(tmp_path):
    chft, lob, dest = str(tmp_path / "chft"), str(tmp_path / "lob"), str(tmp_path / "dest")
    write_fake_store(chft, hours=3)
    write_as_lobstream(chft, lob, 3)
    st = conv.convert_series(Namespace(src=lob, dest=dest, start=ROOT_T0.date(), end=ROOT_T0.date()),
                             "binance.BTCUSDT")
    assert st["hours"] == 24 and st["book_rows"] > 0 and st["trade_rows"] == 3 * 1800

    cfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    a, _ = build_series(chft, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    b, _ = build_series(dest, "binance", "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), cfg)
    end = ROOT_T0 + timedelta(hours=3)
    a, b = a.filter(pl.col("time") <= end), b.filter(pl.col("time") <= end)
    assert a.height == b.height and a.height > 0
    for col in ("book_depth_2bps_min", "book_depth_10bps_min", "book_spread_bps_mean",
                "qc_book_valid_frac", "n_buy", "n_sell", "RV_300s", "OFI_300s"):
        if col not in a.columns:
            continue
        x, y = a[col].fill_nan(None), b[col].fill_nan(None)
        assert (x.is_null() == y.is_null()).all(), col
        diff = (x - y).abs().drop_nulls()
        assert diff.is_empty() or diff.max() < 1e-9, col


def test_okx_ids_map_to_prev_and_final():
    depth = pl.DataFrame({"timestamp_ms": [2, 3], "exchange_ts": [1, 2], "side": ["bid", "ask"],
                          "price": [1.0, 2.0], "quantity": [1.0, 1.0],
                          "first_update_id": [10, 11], "last_update_id": [11, 12]})
    snaps = pl.DataFrame({"timestamp_ms": [2], "side": ["bid"], "price": [1.0], "quantity": [1.0],
                          "last_update_id": [10]})
    b = conv.book_rows("okx", depth, snaps)
    assert b["event_type"].to_list() == ["snapshot", "update", "update"]      # snapshot first on a tie
    assert b["prev_final_update_id"].to_list()[1:] == [10, 11]
    assert b["final_update_id"].to_list() == [10, 11, 12]
    assert b["event_time"].to_list() == [2, 2, 2]                             # never goes backwards
