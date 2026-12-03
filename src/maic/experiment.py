"""run_experiment(config) -- the single entry point.

Reads features + labels from the store, joins them on (asset, time), runs
every walk-forward fold, and writes for each fold:

    {results}/{name}/fold_{k}/predictions.parquet   time, asset, y_true, prob, model, fold
    {results}/{name}/metrics.json                    model + baselines, per fold
    {results}/{name}/config.yaml                     exact config used

One config file = one table in the paper. To run "experiment B that is 75%
like A", copy A's YAML and change the 25%.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from maic import io
from maic.baselines import base_rate, combined_rule, threshold_rule
from maic.config import ExperimentConfig, load_config
from maic.evaluate.metrics import classification_metrics, event_metrics
from maic.features.build import model_feature_columns
from maic.models import make_model, prediction_table
from maic.splits import make_folds, split

LABEL_SIDE_COLUMNS = {"threshold", "in_event", "target", "regime", "p_stress", "fold"}


def fix_known_feature_issues(f: pl.DataFrame) -> pl.DataFrame:
    """Repairs for feature files built before a fix (see docs/DATA_REPORT.md):
    size_HHI must lie in [0, 1] (rolling-sum rounding made a few values < 0)."""
    hhi = [c for c in f.columns if c.startswith("size_HHI_")]
    return f.with_columns([pl.col(c).clip(0.0, 1.0) for c in hhi]) if hhi else f


def load_dataset(cfg: ExperimentConfig) -> pl.DataFrame:
    frames = []
    for asset in cfg.assets:
        f = fix_known_feature_issues(io.read_asset_table(cfg.data_root, cfg.features_dir, asset))
        lab = io.read_asset_table(cfg.data_root, cfg.labels_dir, asset)
        lab = lab.select(["time", "asset"] + [c for c in lab.columns if c in LABEL_SIDE_COLUMNS])
        frames.append(f.join(lab, on=["asset", "time"], how="inner"))
    df = pl.concat(frames, how="diagonal_relaxed").sort("asset", "time")
    # Coin identity is a feature; venue identity is NOT (the held-out venue
    # would otherwise be an unseen category).
    key = "symbol" if "symbol" in df.columns else "asset"
    coins = sorted(df[key].unique().to_list())
    if len(coins) > 1:
        df = df.with_columns(pl.col(key).replace_strict({c: i for i, c in enumerate(coins)}).alias("asset_id"))
    return df


def apply_lock_box(cfg: ExperimentConfig, df: pl.DataFrame) -> pl.DataFrame:
    """Drop held-out venues unless the config explicitly unlocks them."""
    if cfg.unlock_holdout or "venue" not in df.columns or not cfg.holdout_venues:
        return df
    return df.filter(~pl.col("venue").is_in(cfg.holdout_venues))


def load_events(cfg: ExperimentConfig) -> pl.DataFrame | None:
    frames = []
    for asset in cfg.assets:
        p = io.join(cfg.data_root, "events", f"{asset}.parquet")
        if io.exists(p):
            frames.append(io.read_parquet(p))
    return pl.concat(frames) if frames else None


def feature_columns(cfg: ExperimentConfig, df: pl.DataFrame) -> list[str]:
    if cfg.feature_columns:
        return list(cfg.feature_columns)
    cols = model_feature_columns(df, tuple(cfg.drop_feature_prefixes),
                                 extra_exclude=LABEL_SIDE_COLUMNS | {cfg.label_column})
    groups = set(cfg.feature_groups)
    unknown = groups - {"trade", "book"}
    if unknown:
        raise ValueError(f"unknown feature_groups {unknown}")
    keep = []
    for c in cols:
        is_book = c.startswith("book_")
        if (is_book and "book" in groups) or (not is_book and "trade" in groups) or c == "asset_id":
            keep.append(c)
    return keep


def run_experiment(cfg: ExperimentConfig | str | Path, df: pl.DataFrame | None = None) -> dict:
    if not isinstance(cfg, ExperimentConfig):
        cfg = load_config(cfg)
    df = apply_lock_box(cfg, df if df is not None else load_dataset(cfg))
    events = load_events(cfg)
    if events is not None and "venue" in df.columns:
        events = events.filter(pl.col("asset").is_in(df["asset"].unique().to_list()))
    cols = feature_columns(cfg, df)
    out_dir = io.join(cfg.results_dir, cfg.name)
    folds = make_folds(cfg.split.folds, cfg.events.horizon_minutes, cfg.split.embargo_minutes)
    if not folds:
        raise ValueError("config has no folds")

    results = {"name": cfg.name, "features": cols, "folds": [],
               "venues": sorted(df["venue"].unique().to_list()) if "venue" in df.columns else None,
               "holdout_unlocked": cfg.unlock_holdout}
    for fold in folds:
        train, test = split(df, fold)
        train = train.drop_nulls([cfg.label_column])
        test = test.drop_nulls([cfg.label_column])
        if train.is_empty() or test.is_empty():
            results["folds"].append({"fold": fold.number, "skipped": "empty train or test"})
            continue
        Xtr, ytr = train.select(cols).to_numpy(), train[cfg.label_column].to_numpy()
        Xte, yte = test.select(cols).to_numpy(), test[cfg.label_column].to_numpy()
        pos = max(ytr.sum(), 1)
        model = make_model(cfg.model.name, cfg.model.params, cfg.model.seed,
                           pos_weight=float((len(ytr) - pos) / pos))
        if cfg.model.name == "logreg":  # sklearn cannot take NaN
            Xtr, Xte = np.nan_to_num(Xtr), np.nan_to_num(Xte)
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        pred = prediction_table(test, yte, prob, cfg.model.name, fold.number)
        io.write_parquet(pred, io.join(out_dir, f"fold_{fold.number}", "predictions.parquet"))

        fr = {"fold": fold.number, "train_rows": int(len(ytr)), "test_rows": int(len(yte)),
              "train_cut": fold.train_cut.isoformat(),
              "model": classification_metrics(yte, prob, cfg.warning_threshold),
              "base_rate": classification_metrics(yte, base_rate(ytr, len(yte)), cfg.warning_threshold)}
        if cfg.events.measure in df.columns:
            p, cut = threshold_rule(train, test, cfg.events.measure, cfg.label_column, cfg.events.direction)
            fr["threshold_rule"] = classification_metrics(yte, p, 0.5) | {"cut": cut}
        for col, direction in cfg.baseline_rules:
            p, cut = threshold_rule(train, test, col, cfg.label_column, direction)
            fr[f"rule:{col}:{direction}"] = classification_metrics(yte, p, 0.5) | {"cut": cut}
        if len(cfg.baseline_rules) >= 2:
            p, cuts = combined_rule(train, test, cfg.baseline_rules, cfg.label_column)
            fr["rule:combined"] = classification_metrics(yte, p, 0.5) | {"cuts": cuts}
        if events is not None:
            fr["events"] = event_metrics(pred, events, cfg.events.horizon_minutes,
                                         cfg.warning_threshold, cfg.warning_min_minutes,
                                         cfg.features.bar_seconds)
        results["folds"].append(fr)

    if not io._is_gcs(out_dir):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, "metrics.json").write_text(json.dumps(results, indent=2, default=str))
        Path(out_dir, "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    return results
