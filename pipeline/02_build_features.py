"""Stage 2: raw trades -> bars -> features, one parquet per asset-month.

Raw trades are expected as monthly parquet files with columns
time, price, qty, is_buyer_maker (what legacy/v1_scripts/01-03 produce):

    {trades_root}/{ASSET}/{YYYY-MM}.parquet

Example:
    python pipeline/02_build_features.py --config configs/v2_template.yaml --trades-root data/trades
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.features.build import build_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--trades-root", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for asset in cfg.assets:
        files = io.list_parquet(io.join(args.trades_root, asset))
        if not files:
            print(f"[skip] no trades for {asset}")
            continue
        # Months are processed together so rolling windows carry across month boundaries.
        trades = pl.concat([io.read_parquet(f, ["time", "price", "qty", "is_buyer_maker"]) for f in files])
        feats = build_features(trades, asset, cfg.features)
        written = io.write_asset_table(feats, cfg.data_root, cfg.features_dir, asset)
        print(f"[ok] {asset}: {feats.height:,} rows -> {len(written)} files")


if __name__ == "__main__":
    main()
