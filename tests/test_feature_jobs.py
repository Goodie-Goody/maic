"""Monthly, parallel, resumable feature build (pipeline/02_build_features.py)."""
import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from maic import io
from maic.data.cryptohftdata import local_path
from maic.data.feature_jobs import months_between
from tests.raw_fakes import raw_book_hour, raw_trades_hour

REPO = Path(__file__).resolve().parents[1]


def test_months_between():
    m = months_between(date(2025, 6, 28), date(2025, 8, 3))
    assert [x[2] for x in m] == ["2025-06", "2025-07", "2025-08"]
    assert m[0][0] == date(2025, 6, 28) and m[1][1] == date(2025, 7, 31) and m[2][1] == date(2025, 8, 3)
    assert months_between(date(2025, 12, 5), date(2026, 1, 2))[1][2] == "2026-01"


def fake_store(root, start: datetime, hours: int):
    uid = 1
    for k in range(hours):
        hs = start + timedelta(hours=k)
        d, h = hs.date(), hs.hour
        io.write_parquet(raw_trades_hour(hs, seed=k), local_path(root, "binance_spot", "trades", "BTCUSDT", d, h))
        io.write_parquet(raw_book_hour(hs, first_id=uid, seed=k, n_updates=600),
                         local_path(root, "binance_spot", "orderbook", "BTCUSDT", d, h))
        uid += 4000


def run(args, tmp_path):
    cmd = [sys.executable, str(REPO / "pipeline" / "02_build_features.py"), "--config", str(REPO / "configs" / "v2_base.yaml"),
           "--only", "binance.BTCUSDT", "--workers", "2",
           "--log-file", str(tmp_path / "f.log"), "--status-file", str(tmp_path / "f_status.json"),
           "--quality-file", str(tmp_path / "f_quality.jsonl")] + args
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return p


def test_build_two_months_then_resume(tmp_path):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    fake_store(raw, datetime(2025, 7, 31, 21, tzinfo=timezone.utc), hours=5)      # 21:00 Jul 31 -> 02:00 Aug 1
    common = ["--raw-root", raw, "--data-root", out, "--start", "2025-07-31", "--end", "2025-08-01"]
    run(common, tmp_path)
    jul = pl.read_parquet(Path(out) / "features" / "binance.BTCUSDT" / "2025-07.parquet")
    aug = pl.read_parquet(Path(out) / "features" / "binance.BTCUSDT" / "2025-08.parquet")
    assert jul["time"].max() == datetime(2025, 8, 1, tzinfo=timezone.utc) < aug["time"].min()
    # August's first minutes are warm and continue July's book (no fresh snapshot needed)
    first = aug.sort("time").head(1)
    assert first["qc_trades_warm"].item() and first["qc_book_valid_frac"].item() == 1.0
    assert (Path(out) / "book_state" / "binance.BTCUSDT" / "2025-07.npz").exists()
    assert (Path(out) / "quality" / "raw_hours" / "binance.BTCUSDT" / "2025-08.parquet").exists()
    # per-second photos, one file per day; the photo at midnight belongs to the day before
    ph_jul = pl.read_parquet(Path(out) / "photos" / "binance.BTCUSDT" / "2025-07" / "2025-07-31.parquet")
    ph_aug = pl.read_parquet(Path(out) / "photos" / "binance.BTCUSDT" / "2025-08" / "2025-08-01.parquet")
    assert ph_jul.height == 3 * 3600 and ph_jul["time"].max() == datetime(2025, 8, 1, tzinfo=timezone.utc)
    assert ph_aug.height == 2 * 3600 and ph_aug["valid"].all() and "bid_2" in ph_aug.columns
    st = json.loads((tmp_path / "f_status.json").read_text())
    assert st["finished"] and st["ok"] == 2 and st["error"] == 0 and st["name"] == "features"
    q = [json.loads(x) for x in (tmp_path / "f_quality.jsonl").read_text().splitlines()]
    assert {r["ym"] for r in q} == {"2025-07", "2025-08"} and all(r["book_valid_frac_mean"] > 0.9 for r in q)
    assert [r["book_from"] for r in sorted(q, key=lambda r: r["ym"])] == ["fresh (one-day lead-in)", "previous month"]
    assert all(r["raw_hours_dropped"] == 0 and r["mid_trade_gap_bps_median"] is not None for r in q)
    assert (Path(out) / "quality" / "features_quality.parquet").exists()
    # second run: both months skipped
    p = run(common, tmp_path)
    assert "2 already built, 0 to do" in p.stderr


def test_book_carries_into_next_month_without_a_new_snapshot(tmp_path):
    """Only the first hour has a snapshot; ids chain across the month boundary,
    so August's book stays valid by continuing July's saved book."""
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    start, uid = datetime(2025, 7, 31, 22, tzinfo=timezone.utc), 1
    for k in range(4):                                   # 22:00, 23:00 Jul 31; 00:00, 01:00 Aug 1
        hs = start + timedelta(hours=k)
        b = raw_book_hour(hs, first_id=uid, seed=k, n_updates=600)
        if k > 0:
            b = b.filter(pl.col("event_type") != "snapshot")
        uid = int(b["final_update_id"].max()) + 1
        io.write_parquet(raw_trades_hour(hs, seed=k), local_path(raw, "binance_spot", "trades", "BTCUSDT", hs.date(), hs.hour))
        io.write_parquet(b, local_path(raw, "binance_spot", "orderbook", "BTCUSDT", hs.date(), hs.hour))
    run(["--raw-root", raw, "--data-root", out, "--start", "2025-07-31", "--end", "2025-08-01"], tmp_path)
    aug = pl.read_parquet(Path(out) / "features" / "binance.BTCUSDT" / "2025-08.parquet")
    assert aug["qc_book_valid_frac"].drop_nulls().min() == 1.0
    assert aug["qc_book_snapshot_age_min"].max() > 60                # anchored by July's snapshot


def test_a_killed_worker_is_retried(tmp_path, monkeypatch):
    raw, out = str(tmp_path / "raw"), str(tmp_path / "out")
    fake_store(raw, datetime(2025, 7, 31, 21, tzinfo=timezone.utc), hours=5)
    monkeypatch.setenv("MAIC_TEST_KILL_ONCE", f"binance.BTCUSDT 2025-08 {tmp_path / 'killed'}")
    p = run(["--raw-root", raw, "--data-root", out, "--start", "2025-07-31", "--end", "2025-08-01"], tmp_path)
    assert (tmp_path / "killed").exists() and "a worker died" in p.stderr
    st = json.loads((tmp_path / "f_status.json").read_text())
    assert st["finished"] and st["ok"] == 2 and st["error"] == 0
