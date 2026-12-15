"""pipeline/17c_b4_scores.py: the refit must reproduce run_experiment's stored scores
exactly, and a second source identical to the first must agree perfectly."""

import importlib.util
from datetime import timedelta
from pathlib import Path

import polars as pl

from maic import io
from maic.config import EventConfig, ExperimentConfig, ModelConfig, SplitConfig
from maic.experiment import run_experiment
from maic.labels.events import build_event_labels
from tests.conftest import T0

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b4", REPO / "pipeline" / "17c_b4_scores.py")
b4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b4)


def _setup(tmp_path, features):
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
    return root, ExperimentConfig(
        name="smoke", assets=["BTCUSDT", "ETHUSDT", "SOLUSDT"], data_root=root,
        results_dir=str(tmp_path / "results"), events=ev_cfg,
        split=SplitConfig(folds=[(iso(0), iso(7), iso(7), iso(12))], embargo_minutes=15),
        model=ModelConfig(name="xgboost", params={"n_estimators": 30, "max_depth": 3}))


def test_refit_reproduces_and_identical_source_agrees(tmp_path, features, monkeypatch):
    root, cfg = _setup(tmp_path, features)
    run_experiment(cfg)
    model, cut, cols, raw, fold, test_c = b4.fit_frozen(cfg)
    b4.check_reproduced(cfg, test_c)                  # exits if not exact
    monkeypatch.setattr(b4, "WIN_LO", T0 + timedelta(hours=7))
    monkeypatch.setattr(b4, "WIN_HI", T0 + timedelta(hours=12))
    lob = b4.prepare(cfg, b4.lob_frame(cfg, raw, root))
    test_l = b4.test_rows(cfg, lob, fold)
    test_l = test_l.with_columns(pl.Series("prob", model.predict_proba(b4.X(test_l, cols))[:, 1]))
    rows = b4.compare(cfg, cut, test_c, test_l)
    assert len(rows) == 3
    for r in rows:
        assert r["minutes"] > 0 and r["minutes_chft_only"] == 0
        assert r["b4_spearman"] == 1.0 and r["b4_warning_agreement"] == 1.0 and r["b4_pass"]
