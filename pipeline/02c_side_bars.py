"""Per-side depth bars from the saved per-second photos (no book rebuild).

    photos/{series}/{YYYY-MM}/{YYYY-MM-DD}.parquet  ->  side_bars/{series}/{YYYY-MM}.parquet

Columns: time (bar end), qc_book_valid_frac, bid_depth_2bps_min, ask_depth_2bps_min.
Input for the bid-side stress target (robustness, Step 6a).

Example:
    python pipeline/02c_side_bars.py --config configs/v2_base.yaml
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.features.book import photos_to_side_bars  # noqa: E402

COLS = ["time", "valid", "bid_2", "ask_2"]


def one_series(data_root: str, sid: str, bar_seconds: int, threads: int) -> str:
    t0 = time.time()
    files = sorted(f for f in io.list_all(io.join(data_root, "photos", sid)) if f.endswith(".parquet"))
    by_month: dict[str, list[str]] = {}
    for f in files:
        by_month.setdefault(f.rsplit("/", 2)[-2], []).append(f)
    done = io.list_all(io.join(data_root, "side_bars", sid))
    n_new = 0
    for ym, fs in sorted(by_month.items()):
        out = io.join(data_root, "side_bars", sid, f"{ym}.parquet")
        if out in done:
            continue
        with ThreadPoolExecutor(threads) as ex:
            days = list(ex.map(lambda p: io.read_parquet(p, columns=COLS), fs))
        bars = pl.concat([photos_to_side_bars(d, bar_seconds) for d in days if d.height]).sort("time")
        io.write_parquet(bars, out)
        n_new += 1
    return f"[ok] {sid}: {len(by_month)} months ({n_new} new), {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(one_series, cfg.data_root, sid, cfg.features.bar_seconds, args.threads)
                for sid in cfg.assets]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
