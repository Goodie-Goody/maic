"""End to end on synthetic data: trades -> features -> event labels -> run_experiment."""

import json
from datetime import timedelta
from pathlib import Path

import polars as pl

from maic import io
from maic.config import EventConfig, ExperimentConfig, ModelConfig, SplitConfig
from maic.experiment import run_experiment
from maic.labels.events import build_event_labels
from tests.conftest import T0


def test_full_pipeline_runs(tmp_path, features):
    ev_cfg = EventConfig(measure="RV_300s", direction="above", quantile=0.95, lookback_minutes=120,
                         min_duration_minutes=2, cooldown_minutes=30, horizon_minutes=15)
    root = str(tmp_path / "store")
    for asset in features["asset"].unique().to_list():
        f = features.filter(pl.col("asset") == asset)
        io.write_asset_table(f, root, "features", asset)
        labels, events = build_event_labels(f, ev_cfg, bar_seconds=10, refresh_minutes=10)
        io.write_asset_table(labels, root, "labels", asset)
        io.write_parquet(events, io.join(root, "events", f"{asset}.parquet"))

    iso = lambda h: (T0 + timedelta(hours=h)).isoformat()  # noqa: E731
    cfg = ExperimentConfig(
        name="smoke", assets=["BTCUSDT", "ETHUSDT", "SOLUSDT"], data_root=root,
        results_dir=str(tmp_path / "results"), events=ev_cfg,
        split=SplitConfig(folds=[(iso(0), iso(7), iso(7), iso(12))], embargo_minutes=15),
        model=ModelConfig(name="xgboost", params={"n_estimators": 30, "max_depth": 3}),
        warning_threshold=0.5, warning_min_minutes=1,
    )
    res = run_experiment(cfg)
    fold = res["folds"][0]
    assert "skipped" not in fold
    assert fold["model"]["n"] > 0 and "events" in fold and "threshold_rule" in fold
    assert not any(c.startswith("VWAP_") and "dev" not in c for c in res["features"])
    pred = pl.read_parquet(tmp_path / "results" / "smoke" / "fold_1" / "predictions.parquet")
    assert {"time", "asset", "y_true", "prob"} <= set(pred.columns)
    assert pred["time"].min() >= T0 + timedelta(hours=7)
    saved = json.loads(Path(tmp_path / "results" / "smoke" / "metrics.json").read_text())
    assert saved["name"] == "smoke"
