"""The status view renders for running, finished and pre-series status files."""
from datetime import datetime, timezone

from rich.console import Console

from maic.status_view import render, series_from_paths


def text(renderable):
    c = Console(record=True, width=120)
    c.print(renderable)
    return c.export_text()


def base(**kw):
    s = {"pid": 1, "started": "2026-11-30T14:23:00+00:00", "updated": datetime.now(timezone.utc).isoformat(),
         "done": 500, "total": 1000, "ok": 300, "exists": 150, "missing": 50, "error": 0,
         "files_per_s": 12.5, "eta_h": 0.1, "rss_mb": 900, "finished": False}
    s.update(kw)
    return s


def test_render_running_with_series():
    series = {"binance BTCUSDT trades": {"expected": 100, "ok": 60, "exists": 40, "missing": 0, "error": 0},
              "okx ETHUSDT orderbook": {"expected": 100, "ok": 10, "exists": 0, "missing": 3, "error": 1}}
    out = text(render(base(series=series), True))
    assert "RUNNING" in out and "500" in out and "binance" in out and "okx" in out and "ETH" in out


def test_render_dead_and_missing_file():
    assert "NOT RUNNING" in text(render(base(), False))
    assert "No status file" in text(render(None, False))


def test_series_from_bucket_paths():
    paths = ["gs://b/maic_v2/raw/okx_spot/trades/BTC-USDT/2025-07-01/03.parquet",
             "gs://b/maic_v2/raw/binance_spot/orderbook/BTCUSDT/2025-07-01/03.parquet",
             "gs://b/maic_v2/raw/_manifests/x.parquet"]
    s = series_from_paths(paths, 24)
    assert s["okx BTCUSDT trades"]["exists"] == 1 and s["binance BTCUSDT orderbook"]["expected"] == 24
    assert len(s) == 2
