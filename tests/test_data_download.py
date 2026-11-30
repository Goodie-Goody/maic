"""Downloader: paths, symbol naming, decoding, retries, idempotent re-runs, manifest."""

import io
from datetime import date

import polars as pl
import pytest

from maic.data import cryptohftdata as chd
from tests.raw_fakes import ROOT_T0, raw_trades_hour


def parquet_bytes(df):
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content


class FakeSession:
    """Serves a dict {remote_path: bytes}; can fail the first N calls with 429."""
    def __init__(self, files, fail_first=0):
        self.files, self.fail_first, self.calls = files, fail_first, []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        if self.fail_first > 0:
            self.fail_first -= 1
            return FakeResponse(429)
        f = params["file"]
        return FakeResponse(200, self.files[f]) if f in self.files else FakeResponse(404)


def test_paths_and_symbols():
    assert chd.venue_symbol("okx_spot", "BTCUSDT") == "BTC-USDT"
    assert chd.venue_symbol("binance_spot", "BTCUSDT") == "BTCUSDT"
    assert chd.remote_path("bybit_spot", "orderbook", "ETHUSDT", date(2025, 7, 1), 5) == \
        "bybit_spot/2025-07-01/05/ETHUSDT_orderbook.parquet"
    with pytest.raises(ValueError):
        chd.remote_path("bybit_spot", "candles", "ETHUSDT", date(2025, 7, 1), 5)
    assert len(list(chd.hours_between(date(2025, 7, 1), date(2025, 7, 2)))) == 48


def test_decode_plain_and_zstd_parquet():
    import zstandard
    df = raw_trades_hour(ROOT_T0, n=10)
    raw = parquet_bytes(df)
    assert chd.decode(raw).height == 10
    assert chd.decode(zstandard.ZstdCompressor().compress(raw)).height == 10
    with pytest.raises(ValueError):
        chd.decode(b"<html>error</html>")


def test_fetch_retries_and_sends_key(monkeypatch):
    monkeypatch.setattr(chd.time, "sleep", lambda s: None)
    s = FakeSession({"a/b.parquet": b"PAR1xx"}, fail_first=2)
    c = chd.Client(api_key="KEY", session=s, min_interval_s=0)
    assert c.fetch("a/b.parquet") == b"PAR1xx"
    assert len(s.calls) == 3 and s.calls[-1]["api_key"] == "KEY"
    assert c.fetch("missing.parquet") is None


def test_no_key_means_no_key_param(monkeypatch):
    monkeypatch.delenv(chd.ENV_KEY, raising=False)
    s = FakeSession({"a.parquet": b"PAR1"})
    c = chd.Client(session=s, min_interval_s=0)
    c.fetch("a.parquet")
    assert "api_key" not in s.calls[0]


def test_download_range_is_resumable_and_records_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(chd.time, "sleep", lambda s: None)
    d = date(2025, 7, 1)
    files = {chd.remote_path("binance_spot", "trades", "BTCUSDT", d, h): parquet_bytes(raw_trades_hour(ROOT_T0, n=5))
             for h in range(23)}                       # hour 23 does not exist on the server
    s = FakeSession(files)
    client = chd.Client(api_key="K", session=s, min_interval_s=0)
    m = chd.download_range(str(tmp_path), ["binance"], ["BTCUSDT"], ["trades"], d, d, workers=4, client=client)
    assert m.height == 24
    assert (m["status"] == "ok").sum() == 23 and (m["status"] == "missing").sum() == 1
    n_calls = len(s.calls)
    m2 = chd.download_range(str(tmp_path), ["binance"], ["BTCUSDT"], ["trades"], d, d, client=client)
    assert (m2["status"] == "exists").sum() == 23
    assert len(s.calls) == n_calls + 1               # only the missing hour is asked for again
    assert len(list(chd.raw_hours(str(tmp_path), "binance_spot", "trades", "BTCUSDT", d, d))) == 23


def test_unwrap_stores_bytes_as_is_and_counts_rows():
    import zstandard
    raw = parquet_bytes(raw_trades_hour(ROOT_T0, n=37))
    for payload in (raw, zstandard.ZstdCompressor().compress(raw)):
        data, rows = chd.unwrap(payload)
        assert data == raw and rows == 37
    with pytest.raises(ValueError):
        chd.unwrap(raw[:-10])                         # cut-off file is refused


def test_downloaded_files_read_back_and_progress_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(chd.time, "sleep", lambda s: None)
    d = date(2025, 7, 1)
    files = {chd.remote_path("binance_spot", "trades", "BTCUSDT", d, h): parquet_bytes(raw_trades_hour(ROOT_T0, n=5))
             for h in range(24)}
    seen = []
    client = chd.Client(api_key="K", session=FakeSession(files), min_interval_s=0)
    chd.download_range(str(tmp_path), ["binance"], ["BTCUSDT"], ["trades"], d, d, workers=3,
                       client=client, on_progress=seen.append)
    assert seen[0]["done"] == 0 and seen[-1]["finished"] and seen[-1]["ok"] == 24
    p = chd.local_path(str(tmp_path), "binance_spot", "trades", "BTCUSDT", d, 5)
    assert pl.read_parquet(p).height == 5
