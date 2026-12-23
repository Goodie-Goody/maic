"""Explorer page builds from raw files (needs plotly; skipped if missing)."""

from datetime import timedelta

import pytest

from maic import io
from maic.data.cryptohftdata import local_path, venue_symbol
from tests.raw_fakes import ROOT_T0, raw_book_hour, raw_trades_hour

plotly = pytest.importorskip("plotly")


def test_explorer_writes_html(tmp_path):
    from maic.explore import build_report
    root = str(tmp_path / "raw")
    for ex, seed in (("binance_spot", 1), ("okx_spot", 2)):
        sym = venue_symbol(ex, "BTCUSDT")
        io.write_parquet(raw_trades_hour(ROOT_T0, seed=seed), local_path(root, ex, "trades", sym, ROOT_T0.date(), 0))
        io.write_parquet(raw_book_hour(ROOT_T0, seed=seed), local_path(root, ex, "orderbook", sym, ROOT_T0.date(), 0))
    out = build_report(root, ROOT_T0.date(), [0], ["BTCUSDT"], ["binance", "bybit", "okx"], str(tmp_path / "x.html"))
    html = open(out, encoding="utf-8").read()
    assert "BTCUSDT: Depth within 2 bps" in html and "Binance" in html and "Okx" in html
    assert "<table>" in html
