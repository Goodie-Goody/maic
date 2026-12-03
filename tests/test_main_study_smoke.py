"""Main-study path end to end on fake raw files:
raw hours -> trade + book features -> depth-collapse labels -> experiment, OKX locked."""

import json
from datetime import timedelta
from pathlib import Path

import polars as pl

from maic import io
from maic.config import EventConfig, ExperimentConfig, FeatureConfig, ModelConfig, SplitConfig
from maic.data.cryptohftdata import local_path, venue_symbol
from maic.data.series import build_series
from maic.experiment import run_experiment
from maic.labels.events import build_event_labels
from tests.raw_fakes import ROOT_T0, raw_book_hour, raw_trades_hour

HOURS = 12


def fake_venue(root, venue, exchange_id, seed):
    d = ROOT_T0.date()
    sym = venue_symbol(exchange_id, "BTCUSDT")
    uid = 1
    for h in range(HOURS):
        hs = ROOT_T0 + timedelta(hours=h)
        io.write_parquet(raw_trades_hour(hs, seed=seed * 100 + h), local_path(root, exchange_id, "trades", sym, d, h))
        io.write_parquet(raw_book_hour(hs, first_id=uid, seed=seed * 100 + h),
                         local_path(root, exchange_id, "orderbook", sym, d, h))
        uid += 4000


def test_main_study_runs_and_keeps_okx_locked(tmp_path):
    raw, store = str(tmp_path / "raw"), str(tmp_path / "store")
    fake_venue(raw, "binance", "binance_spot", 1)
    fake_venue(raw, "okx", "okx_spot", 2)
    fcfg = FeatureConfig(bar_seconds=60, windows_s=(60, 300))
    ecfg = EventConfig(measure="book_depth_10bps_min", direction="below", quantile=0.05,
                       lookback_minutes=120, min_duration_minutes=1, cooldown_minutes=10, horizon_minutes=15)
    for venue in ("binance", "okx"):
        feats, _ = build_series(raw, venue, "BTCUSDT", ROOT_T0.date(), ROOT_T0.date(), fcfg)
        sid = feats["asset"][0]
        io.write_asset_table(feats, store, "features", sid)
        labels, events = build_event_labels(feats, ecfg, bar_seconds=60, refresh_minutes=10, min_history=30)
        io.write_asset_table(labels, store, "labels", sid)
        io.write_parquet(events, io.join(store, "events", f"{sid}.parquet"))

    iso = lambda h: (ROOT_T0 + timedelta(hours=h)).isoformat()  # noqa: E731
    base = dict(assets=["binance.BTCUSDT", "okx.BTCUSDT"], data_root=store, results_dir=str(tmp_path / "res"),
                features=fcfg, events=ecfg, model=ModelConfig(params={"n_estimators": 20, "max_depth": 2}),
                split=SplitConfig(folds=[(iso(0), iso(8), iso(8), iso(12))], embargo_minutes=10),
                baseline_rules=[["RV_300s", "above"], ["book_depth_10bps_min", "below"]],
                baselines=["rule:RV_300s:above", "combined"])

    locked = run_experiment(ExperimentConfig(name="locked", **base))
    assert locked["venues"] == ["binance"] and not locked["holdout_unlocked"]
    fold = locked["folds"][0]
    assert "skipped" not in fold
    assert {"model", "rule:RV_300s:above", "combined"} <= set(fold["scores"])
    assert any(c.startswith("book_") for c in locked["features"])
    pred = pl.read_parquet(tmp_path / "res" / "locked" / "fold_1" / "predictions.parquet")
    assert set(pred["asset"].unique()) == {"binance.BTCUSDT"}

    trade_only = run_experiment(ExperimentConfig(name="trade_only", feature_groups=["trade"], **base))
    assert not any(c.startswith(("book_", "clock_")) for c in trade_only["features"])
    clocked = run_experiment(ExperimentConfig(name="clocked", feature_groups=["book", "clock"], **base))
    feats = clocked["features"]
    assert {"clock_day_sin", "clock_sun"} <= set(feats) and not any(c.startswith("RV_") for c in feats)

    opened = run_experiment(ExperimentConfig(name="opened", unlock_holdout=True, **base))
    assert opened["venues"] == ["binance", "okx"]
    saved = json.loads(Path(tmp_path / "res" / "opened" / "metrics.json").read_text())
    assert saved["holdout_unlocked"] is True
