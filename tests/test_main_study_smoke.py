"""Main-study path end to end on fake raw files:
raw hours -> trade + book features -> depth-collapse labels -> experiment, OKX locked."""

import json
from datetime import datetime, timedelta, timezone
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


def test_relative_features_are_past_only_and_per_series():
    import numpy as np
    from maic.experiment import add_relative_features
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n = 10 * 1440
    times = [t0 + timedelta(minutes=i) for i in range(n)]
    big = pl.DataFrame({"time": times, "asset": "a", "book_depth_2bps_min": np.full(n, 1000.0),
                        "threshold": np.full(n, 500.0), "RV_300s": np.full(n, 2.0)})
    small = big.with_columns(pl.lit("b").alias("asset"), pl.col("book_depth_2bps_min") / 100)
    df = pl.concat([big, small]).with_columns(pl.col("time").dt.cast_time_unit("us"))
    df = df.with_columns(pl.when((pl.col("asset") == "a") & (pl.col("time") == times[-1]))
                         .then(10.0).otherwise(pl.col("book_depth_2bps_min")).alias("book_depth_2bps_min"))
    out = add_relative_features(df, {"book", "trade"})
    a = out.filter(pl.col("asset") == "a")
    b = out.filter(pl.col("asset") == "b")
    # same relative level for both series although raw depth differs 100x
    assert abs(a["relbook_depth_2bps_min"][5000]) < 1e-9 and abs(b["relbook_depth_2bps_min"][5000]) < 1e-9
    assert a["relbook_depth_2bps_min"][:1440].is_null().all()            # needs a day of history
    # the last-minute drop shows up at once, and does not leak into earlier rows
    assert a["relbook_depth_2bps_min"][-1] < -4 and abs(a["relbook_depth_2bps_min"][-2]) < 1e-9
    assert abs(a["relbook_depth_vs_line"][0] - np.log(2)) < 1e-9
    assert a["relbook_depth_chg_5m"][-1] < -4 and a["relbook_depth_chg_5m"][3] is None
    assert abs(a["reltrade_RV_300s"][5000]) < 1e-9


def test_depth_vs_line_input_uses_the_main_line_when_given():
    import numpy as np
    from maic.experiment import add_relative_features
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pl.DataFrame({"time": [t0 + timedelta(minutes=i) for i in range(10)], "asset": "a",
                       "book_depth_2bps_min": np.full(10, 100.0), "threshold": np.full(10, 1.0),
                       "feature_line": np.full(10, 50.0)}).with_columns(pl.col("time").dt.cast_time_unit("us"))
    out = add_relative_features(df, {"book"})
    assert abs(out["relbook_depth_vs_line"][0] - np.log(2)) < 1e-12      # 100 / 50, not 100 / 1


def test_depth_change_inputs_work_with_10_second_bars():
    import numpy as np
    from maic.experiment import add_relative_features
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n = 200
    df = pl.DataFrame({"time": [t0 + timedelta(seconds=10 * i) for i in range(n)], "asset": "a",
                       "book_depth_2bps_min": np.exp(np.arange(n) / 100.0), "threshold": np.ones(n)}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    out = add_relative_features(df, {"book"}, bar_seconds=10)
    chg = out["relbook_depth_chg_5m"]
    assert chg.null_count() == 30 and abs(chg[100] - 0.30) < 1e-9          # 5 min = 30 bars of 10 s


def test_lockbox_transfer_trains_without_okx_and_scores_only_okx(tmp_path):
    import pytest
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
                baselines=["rule:RV_300s:above"], train_venues=["binance"], test_venues=["okx"])
    with pytest.raises(ValueError, match="lock box"):
        run_experiment(ExperimentConfig(name="still_locked", **base))
    r = run_experiment(ExperimentConfig(name="transfer", unlock_holdout=True, **base))
    fold = r["folds"][0]
    assert "skipped" not in fold and r["test_venues"] == ["okx"]
    pred = pl.read_parquet(tmp_path / "res" / "transfer" / "fold_1" / "predictions.parquet")
    assert set(pred["asset"].unique()) == {"okx.BTCUSDT"}
    # training rows = binance only: same count as a binance-only run of the same fold
    b = run_experiment(ExperimentConfig(name="b_only", unlock_holdout=True,
                                        **{**base, "test_venues": ["binance"]}))
    assert fold["train_rows"] == b["folds"][0]["train_rows"]
