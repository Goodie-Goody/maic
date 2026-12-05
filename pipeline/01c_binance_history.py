"""Part B data: Binance spot trades, monthly, from Binance's free public archive (data.binance.vision).

    https://data.binance.vision/data/spot/monthly/trades/{SYM}/{SYM}-trades-{YYYY-MM}.zip  (+ .CHECKSUM)
    ->  {root}/binance_history/trades/{SYM}/{YYYY-MM}.parquet
        {root}/binance_history/manifest/{SYM}-{YYYY-MM}.json   (rows, id gaps, time range, checksum)

Each month is checked against Binance's SHA-256 checksum, converted to parquet in a streaming way
(low memory, so it can run beside other jobs) and the zip/CSV deleted. Trade-id gaps are counted
(missing trades = data-quality notes for the data report). Timestamps: milliseconds until 2024,
microseconds from 2025 (Binance changed the format); detected per file. Resumable: months already
written are skipped.

Example (first try one month):
    python pipeline/01c_binance_history.py --root gs://YOUR_BUCKET/maic_v2 --symbols BTCUSDT --start 2022-11 --end 2022-11
    python pipeline/01c_binance_history.py --root gs://YOUR_BUCKET/maic_v2 --start 2021-01 --end 2025-12 --workers 2
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402

BASE = "https://data.binance.vision/data/spot/monthly/trades"
COLS = ["trade_id", "price", "qty", "quote_qty", "time_raw", "is_buyer_maker", "is_best_match"]


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    out = []
    while (y, m) <= (ye, me):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def fetch(url: str, dest: Path, tries: int = 4) -> None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                while chunk := r.read(8 << 20):
                    f.write(chunk)
            return
        except Exception as e:  # noqa: BLE001
            if k == tries - 1 or (hasattr(e, "code") and e.code == 404):
                raise
            time.sleep(5 * (k + 1))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def csv_to_parquet(csv: Path, out: Path) -> dict:
    """Stream the CSV to parquet; return row count, id range and gaps, time range, time unit."""
    with csv.open() as fh:
        first = fh.readline()
        header = not first.split(",")[0].strip().isdigit()
        data_line = fh.readline() if header else first
    t0 = int(data_line.split(",")[4])
    unit = "us" if t0 > 10**14 else "ms"
    lf = pl.scan_csv(csv, has_header=header, new_columns=COLS,
                     schema_overrides={"trade_id": pl.Int64, "price": pl.Float64, "qty": pl.Float64,
                                       "quote_qty": pl.Float64, "time_raw": pl.Int64,
                                       "is_buyer_maker": pl.Boolean, "is_best_match": pl.Boolean})
    lf = lf.select("trade_id", pl.from_epoch("time_raw", time_unit=unit).dt.replace_time_zone("UTC")
                   .dt.cast_time_unit("us").alias("time"), "price", "qty", "is_buyer_maker")
    lf.sink_parquet(out, compression="zstd")
    st = pl.scan_parquet(out).select(pl.len().alias("rows"), pl.col("trade_id").min().alias("id_min"),
                                      pl.col("trade_id").max().alias("id_max"),
                                      pl.col("time").min().alias("t_min"), pl.col("time").max().alias("t_max"),
                                      (pl.col("time").diff() < pl.duration(microseconds=0)).sum().alias("time_backwards")
                                      ).collect().row(0, named=True)
    st["id_missing"] = int(st["id_max"] - st["id_min"] + 1 - st["rows"])
    st["t_min"], st["t_max"], st["time_unit"] = str(st["t_min"]), str(st["t_max"]), unit
    return st


def one(root: str, sym: str, ym: str, tmp_root: Path) -> str:
    out = io.join(root, "binance_history", "trades", sym, f"{ym}.parquet")
    if io.exists(out):
        return f"[skip] {sym} {ym}"
    t = time.time()
    with tempfile.TemporaryDirectory(dir=tmp_root) as d:
        d = Path(d)
        name = f"{sym}-trades-{ym}.zip"
        zp = d / name
        try:
            fetch(f"{BASE}/{sym}/{name}", zp)
        except Exception as e:  # noqa: BLE001
            return f"[missing] {sym} {ym}: {e}"
        fetch(f"{BASE}/{sym}/{name}.CHECKSUM", d / "sum")
        want = (d / "sum").read_text().split()[0].strip()
        got = sha256(zp)
        if got != want:
            return f"[error] {sym} {ym}: checksum mismatch"
        with zipfile.ZipFile(zp) as z:
            member = z.namelist()[0]
            z.extract(member, d)
        zp.unlink()
        pq = d / "out.parquet"
        st = csv_to_parquet(d / member, pq)
        (d / member).unlink()
        io.upload_file(str(pq), out)
        st.update({"symbol": sym, "month": ym, "sha256": got, "source": f"{BASE}/{sym}/{name}"})
        io.write_bytes(json.dumps(st, indent=1).encode(),
                       io.join(root, "binance_history", "manifest", f"{sym}-{ym}.json"))
    return (f"[ok] {sym} {ym}: {st['rows']:,} trades, {st['id_missing']:,} ids missing, "
            f"{st['time_backwards']} out of order, {time.time() - t:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--start", default="2021-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tmp", default=tempfile.gettempdir(), help="local scratch; needs ~15 GB per worker")
    args = ap.parse_args()
    jobs = [(s, m) for s in args.symbols for m in months(args.start, args.end)]
    print(f"[plan] {len(jobs)} symbol-months -> {args.root}/binance_history/", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one, args.root, s, m, Path(args.tmp)) for s, m in jobs]
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[error] {type(e).__name__}: {e}", flush=True)
    print("=== all done", flush=True)


if __name__ == "__main__":
    main()
