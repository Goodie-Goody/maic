"""Part B: 1-minute bars and features from Binance trade history (2021-2025), plus both stand-ins.

Stage bars      {root}/binance_history/trades/{SYM}/{YYYY-MM}.parquet
                -> {root}/binance_history/bars/{SYM}/{YYYY-MM}.parquet       (resumable, per month)
                Each month is copied to local disk once and processed one day at a time (~1-2 GB RAM).
Stage features  all months of a symbol -> the main study's trade features (same formulas and windows,
                from the config) + amihud_bps_per_m + sweep_bps_per_m
                -> {root}/binance_history/features/binance.{SYM}/{YYYY-MM}.parquet

    python pipeline/12_partb_bars.py --config configs/v2_base.yaml --stage bars --workers 3
    python pipeline/12_partb_bars.py --config configs/v2_base.yaml --stage features

Note: months are built independently, so the first bar of each month has no previous price; its
return enters RV/ILLIQ sums as 0 (one bar in ~44,000). The stand-ins use bar closes across months.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.features.build import bars_to_features  # noqa: E402
from maic.partb import add_proxies, day_bars, day_starts, month_range, regularize  # noqa: E402

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def month_bars(root: str, sym: str, ym: str, bar_seconds: int, clip: float) -> str:
    out = io.join(root, "binance_history", "bars", sym, f"{ym}.parquet")
    if io.exists(out):
        return f"[skip] {sym} {ym}"
    src = io.join(root, "binance_history", "trades", sym, f"{ym}.parquet")
    if not io.exists(src):
        return f"[missing] {sym} {ym}: no trade file"
    t0 = time.time()

    def build(local):
        parts, prev, n = [], None, 0
        lf = pl.scan_parquet(local)
        for d in day_starts(ym):
            day = lf.filter((pl.col("time") >= d) & (pl.col("time") < d + timedelta(days=1))).sort("trade_id").collect()
            if day.height == 0:
                continue
            n += day.height
            parts.append(day_bars(day, bar_seconds, clip, prev))
            prev = float(day["price"][-1])
        return regularize(pl.concat(parts), bar_seconds), n

    bars, n = io.with_local_copy(src, build)
    io.write_parquet(bars, out)
    return f"[ok] {sym} {ym}: {n:,} trades -> {bars.height:,} bars, {time.time() - t0:.0f}s"


def features(cfg, root: str, sym: str, bar_seconds: int) -> str:
    files = sorted(f for f in io.list_parquet(io.join(root, "binance_history", "bars", sym)))
    bars = regularize(pl.concat([io.read_parquet(f) for f in files]).sort("time"), bar_seconds)
    feats = add_proxies(bars_to_features(bars, cfg.features)).with_columns(pl.lit(f"binance.{sym}").alias("asset"))
    io.write_asset_table(feats, root, "binance_history/features", f"binance.{sym}")
    p = feats.select(pl.col("amihud_bps_per_m").null_count(), pl.col("sweep_bps_per_m").null_count()).row(0)
    return (f"[ok] features binance.{sym}: {feats.height:,} minutes from {len(files)} months, "
            f"{feats['time'].min()} -> {feats['time'].max()}; minutes with no trades {p[0]:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["bars", "features"], required=True)
    ap.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    ap.add_argument("--start", default="2021-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cfg = load_config(a.config)
    root, bs = cfg.data_root, cfg.features.bar_seconds
    if a.stage == "bars":
        jobs = [(s, m) for s in a.symbols for m in month_range(a.start, a.end)]
        print(f"[plan] {len(jobs)} symbol-months, {a.workers} workers", flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            futs = [ex.submit(month_bars, root, s, m, bs, cfg.features.log_return_clip) for s, m in jobs]
            for f in as_completed(futs):
                try:
                    print(f.result(), flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[error] {type(e).__name__}: {e}", flush=True)
    else:
        for s in a.symbols:
            print(features(cfg, root, s, bs), flush=True)
    print("=== all done", flush=True)


if __name__ == "__main__":
    main()
