"""Fit one config on everything before --train-end and store it as a frozen bundle.

Unlike 04_train.py this needs no test month: use it before new days are looked at.
Log the printed id in docs/results/ITERATIONS.md.

    python pipeline/04c_freeze.py --config configs/v3/xgboost_r3.yaml --train-end 2026-12-14 --out frozen/r3.joblib
"""

import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.experiment import (add_inputs, apply_lock_box, feature_columns, fit_model, load_dataset,  # noqa: E402
                             needed_columns)
from maic.live import make_bundle, save_bundle  # noqa: E402
from maic.splits import _ts  # noqa: E402


def freeze(cfg, train_end: str, out: str) -> str:
    if io.exists(out):
        raise FileExistsError(f"{out} exists: a frozen bundle is never overwritten")
    cut = _ts(train_end) - timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
    start = min(_ts(f[0]) for f in cfg.split.folds)
    df = add_inputs(cfg, apply_lock_box(cfg, load_dataset(cfg, needed_columns(cfg))))
    cols = feature_columns(cfg, df)
    train = df.filter((pl.col("time") >= start) & (pl.col("time") < cut)).drop_nulls([cfg.label_column])
    if cfg.train_venues is not None:
        train = train.filter(pl.col("venue").is_in(cfg.train_venues))
    if train.is_empty() or train["time"].max() < cut - timedelta(days=2):
        raise ValueError(f"no labelled rows in the last 2 days before {cut}: build features and labels first")
    fitted = fit_model(cfg, train, cols, cut)
    bid = save_bundle(make_bundle(cfg, fitted, cols, df, cut), out)
    print(f"{cfg.name}: {train.height:,} training rows to {train['time'].max()}, cut {fitted['cut']:.6f}, id {bid}")
    return bid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    freeze(load_config(a.config), a.train_end, a.out)
