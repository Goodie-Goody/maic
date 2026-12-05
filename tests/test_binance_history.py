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
