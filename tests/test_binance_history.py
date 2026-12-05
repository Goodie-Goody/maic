import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import polars as pl

spec = importlib.util.spec_from_file_location("bh", Path(__file__).parents[1] / "pipeline" / "01c_binance_history.py")
bh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bh)


def _zip(tmp, ym, rows, header=False):
    csv = tmp / f"BTCUSDT-trades-{ym}.csv"
    lines = (["id,price,qty,quote_qty,time,is_buyer_maker,is_best_match"] if header else []) + rows
    csv.write_text("\n".join(lines) + "\n")
    zp = tmp / f"BTCUSDT-trades-{ym}.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.write(csv, csv.name)
    (tmp / (zp.name + ".CHECKSUM")).write_text(hashlib.sha256(zp.read_bytes()).hexdigest() + "  " + zp.name)
    return zp


def test_months():
    assert bh.months("2021-11", "2022-02") == ["2021-11", "2021-12", "2022-01", "2022-02"]


def test_download_convert_ms_and_us(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    _zip(src, "2022-11", ["1,100.5,0.1,10.05,1667260800000,True,True",
                          "2,100.6,0.2,20.12,1667260801000,False,True",
                          "5,100.4,0.3,30.12,1667260800500,True,True"])           # ids 3-4 missing, 1 backwards
    _zip(src, "2025-01", ["10,90000,0.01,900,1735689600000000,False,True",
                          "11,90001,0.02,1800,1735689600100000,True,True"], header=True)
    monkeypatch.setattr(bh, "fetch", lambda url, dest, tries=4: dest.write_bytes((src / url.rsplit("/", 1)[1]).read_bytes()))
    monkeypatch.setattr(bh, "days_in", lambda pq: set(range(1, 32)))         # these two months: complete
    root = str(tmp_path / "store")
    out = [bh.one(root, "BTCUSDT", m, tmp_path) for m in ("2022-11", "2025-01")]
    assert out[0].startswith("[ok]") and "2 ids missing" in out[0] and "1 out of order" in out[0]
    d = pl.read_parquet(Path(root, "binance_history", "trades", "BTCUSDT", "2022-11.parquet"))
    assert d.columns == ["trade_id", "time", "price", "qty", "is_buyer_maker"] and d.height == 3
    assert str(d["time"][0]) == "2022-11-01 00:00:00+00:00"
    e = pl.read_parquet(Path(root, "binance_history", "trades", "BTCUSDT", "2025-01.parquet"))
    assert str(e["time"][1]) == "2025-01-01 00:00:00.100000+00:00"                  # microsecond file
    m = json.loads(Path(root, "binance_history", "manifest", "BTCUSDT-2025-01.json").read_text())
    assert m["time_unit"] == "us" and m["rows"] == 2
    assert bh.one(root, "BTCUSDT", "2022-11", tmp_path).startswith("[skip]")             # resumable
    assert not list(tmp_path.glob("tmp*"))                                              # scratch cleaned


def test_missing_days_are_filled_from_daily_files(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    day = 86_400_000
    t1 = 1667260800000                                                         # 2022-11-01
    full = [f"{i},100,0.1,10,{t1 + d * day},True,True" for i, d in enumerate(range(30), 1) if d not in (4, 5)]
    _zip(src, "2022-11", full)                                                 # 5th and 6th Nov absent
    z = _zip(src, "2022-11-05", ["5,101,0.1,10.1,%d,False,True" % (t1 + 4 * day)])
    monkeypatch.setattr(bh, "fetch", lambda url, dest, tries=4: dest.write_bytes((src / url.rsplit("/", 1)[1]).read_bytes()))
    root = str(tmp_path / "store")
    msg = bh.one(root, "BTCUSDT", "2022-11", tmp_path)
    assert "1 days filled from daily files" in msg and "1 days MISSING" in msg, msg
    m = json.loads(Path(root, "binance_history", "manifest", "BTCUSDT-2022-11.json").read_text())
    assert m["days_from_daily_files"] == [5] and m["days_missing"] == [6] and m["rows"] == 29


def test_streaming_and_unpacked_paths_agree(tmp_path):
    rows = [f"{i},{100 + i / 10},0.1,10,{1667260800000 + i * 1000},{'True' if i % 2 else 'False'},True"
            for i in range(1, 2000)]
    zp = _zip(tmp_path, "2022-11", rows, header=True)
    a = tmp_path / "a.parquet"
    st = bh.zip_stream_to_parquet(zp, a)
    with zipfile.ZipFile(zp) as z:
        z.extract(z.namelist()[0], tmp_path / "x")
    b = tmp_path / "b.parquet"
    bh.csv_to_parquet(next((tmp_path / "x").iterdir()), b)
    assert pl.read_parquet(a).equals(pl.read_parquet(b)) and st["rows"] == 1999 and st["time_unit"] == "ms"
