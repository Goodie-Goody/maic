"""Stage 3: features -> labels.

    --method events        v2 target: causal stress events + onset within horizon (default)
    --method hmm_filter    v1-style HMM, walk-forward refit + forward filter (causal baseline)
    --method hmm_viterbi   v1 exactly: global fit + Viterbi (look-ahead; only for the Phase 2 rerun)

Example:
    python pipeline/03_make_labels.py --config configs/v2_template.yaml --method events
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.labels.events import build_event_labels  # noqa: E402
from maic.labels.hmm import decode, fit_hmm, walk_forward_filter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--method", default="events", choices=["events", "hmm_filter", "hmm_viterbi"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    for asset in cfg.assets:
        feats = io.read_asset_table(cfg.data_root, cfg.features_dir, asset)
        if args.method == "events":
            labels, events = build_event_labels(feats, cfg.events, cfg.features.bar_seconds)
            io.write_parquet(events, io.join(cfg.data_root, "events", f"{asset}.parquet"))
            print(f"[ok] {asset}: {events.height} events, "
                  f"target rate {labels['target'].mean():.4f}")
        elif args.method == "hmm_filter":
            labels = walk_forward_filter(feats, cfg.split.folds)
            labels = labels.with_columns((pl.col("regime") == 2).cast(pl.Int8).alias("target"))
        else:
            labels = decode(fit_hmm(feats), feats, "viterbi")
            labels = labels.with_columns((pl.col("regime") == 2).cast(pl.Int8).alias("target"))
        io.write_asset_table(labels, cfg.data_root, cfg.labels_dir, asset)


if __name__ == "__main__":
    main()
