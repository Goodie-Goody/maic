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
    assert jul["time"].max() < datetime(2025, 8, 1, tzinfo=timezone.utc) <= aug["time"].min()
    # August's first minutes are warm and have a valid book: the July lead-in was replayed
    first = aug.sort("time").head(1)
    assert first["qc_trades_warm"].item() and first["qc_book_valid_frac"].item() == 1.0
    st = json.loads((tmp_path / "f_status.json").read_text())
    assert st["finished"] and st["ok"] == 2 and st["error"] == 0 and st["name"] == "features"
    q = [json.loads(x) for x in (tmp_path / "f_quality.jsonl").read_text().splitlines()]
    assert {r["ym"] for r in q} == {"2025-07", "2025-08"} and all(r["book_valid_frac_mean"] > 0.9 for r in q)
    assert (Path(out) / "quality" / "features_quality.parquet").exists()
    # second run: both months skipped
    p = run(common, tmp_path)
    assert "2 already built, 0 to do" in p.stderr
