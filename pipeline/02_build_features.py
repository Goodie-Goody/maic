"""Stage 2: raw files -> one feature table per series (trade + book features).

Main study (CryptoHFTData raw files from stage 1):
    python pipeline/02_build_features.py --config configs/v2_base.yaml \\
        --raw-root gs://YOUR_BUCKET/maic_v2 --start 2026-10-01 --end 2026-10-14

Long-history study (legacy Binance monthly trade parquet, trades only):
    python pipeline/02_build_features.py --config configs/v1_rerun.yaml --trades-root data/trades

Series in the config look like "binance.BTCUSDT". Each one is processed on its
own (run several commands in parallel with --only to use more CPU cores).
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.data.series import build_series, split_series_id  # noqa: E402
from maic.features.build import build_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-root", help="CryptoHFTData raw store (stage 1 output)")
    ap.add_argument("--trades-root", help="legacy: {root}/{ASSET}/{YYYY-MM}.parquet trade files")
    ap.add_argument("--start", type=date.fromisoformat)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--only", nargs="*", help="build just these series ids")
    ap.add_argument("--no-book", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    series = args.only or cfg.assets

    for sid in series:
        if args.raw_root:
            if not (args.start and args.end):
                ap.error("--start and --end are required with --raw-root")
            venue, symbol = split_series_id(sid)
            feats, stats = build_series(args.raw_root, venue, symbol, args.start, args.end,
                                        cfg.features, with_book=not args.no_book)
            print(f"[ok] {sid}: {feats.height:,} bars | {json.dumps(stats)}")
        elif args.trades_root:
            files = io.list_parquet(io.join(args.trades_root, sid))
            if not files:
                print(f"[skip] no trades for {sid}")
                continue
            trades = pl.concat([io.read_parquet(f, ["time", "price", "qty", "is_buyer_maker"]) for f in files])
            feats = build_features(trades, sid, cfg.features)
            print(f"[ok] {sid}: {feats.height:,} rows")
        else:
            ap.error("give --raw-root or --trades-root")
        io.write_asset_table(feats, cfg.data_root, cfg.features_dir, sid)


if __name__ == "__main__":
    main()
