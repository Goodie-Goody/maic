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
    assert fold["model"]["n"] > 0 and "events_all" in fold["scores"]["model"]
    assert {"all", "unscheduled"} <= set(fold["scores"]["model"])
    assert not any(c.startswith("VWAP_") and "dev" not in c for c in res["features"])
    pred = pl.read_parquet(tmp_path / "results" / "smoke" / "fold_1" / "predictions.parquet")
    assert {"time", "asset", "y_true", "prob"} <= set(pred.columns)
    assert pred["time"].min() >= T0 + timedelta(hours=7)
    saved = json.loads(Path(tmp_path / "results" / "smoke" / "metrics.json").read_text())
    assert saved["name"] == "smoke"


def test_baselines_only_run(tmp_path, features):
    """model: none -> every score baseline runs, on all rows and unscheduled rows."""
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
    names = ["base_rate", "clock", "rule:RV_300s:above", "combined", "recent_same", "recent_other", "hmm"]
    cfg = ExperimentConfig(
        name="base", assets=["BTCUSDT", "ETHUSDT", "SOLUSDT"], data_root=root,
        results_dir=str(tmp_path / "results"), events=ev_cfg,
        split=SplitConfig(folds=[(iso(0), iso(7), iso(7), iso(12))], embargo_minutes=15),
        model=ModelConfig(name="none"), baselines=names,
        baseline_rules=[["RV_300s", "above"], ["Kyle_lambda_300s", "above"]],
        scheduled_windows=[["daily", "03:00", "03:30"]],   # T0 = 00:00 UTC = 19:00 NY: 08:00-08:30 UTC
    )
    res = run_experiment(cfg)
    fold = res["folds"][0]
    assert set(fold["scores"]) == set(names)
    assert fold["test_rows_unscheduled"] < fold["test_rows"]
    for n in names:
        assert fold["scores"][n]["all"]["n"] > 0 and "unscheduled" in fold["scores"][n]
    br = fold["scores"]["base_rate"]["all"]
    assert abs(br["pr_auc"] - br["base_rate"]) < 1e-9            # a constant score is worth the base rate
    assert fold["scores"]["hmm"]["all"]["roc_auc"] == fold["scores"]["hmm"]["all"]["roc_auc"]  # not NaN
    sc = pl.read_parquet(tmp_path / "results" / "base" / "fold_1" / "scores.parquet")
    assert {"time", "asset", "y_true", "unscheduled", "clock", "hmm"} <= set(sc.columns)
    import subprocess
    import sys
    script = Path(__file__).resolve().parents[1] / "pipeline" / "04b_summarise.py"
    import json
    mpath = tmp_path / "results" / "base" / "metrics.json"
    saved = json.loads(mpath.read_text())
    for r in saved["folds"][0]["scores"].values():
        for sub in ("all", "unscheduled"):
            r[f"events_{sub}"] = r.get(f"events_{sub}", {}) | {"event_recall_at_5m": 0.25}
    mpath.write_text(json.dumps(saved))
    r = subprocess.run([sys.executable, str(script), "--name", "base", "--results", str(tmp_path / "results"),
                        "--n-boot", "5", "--out", str(tmp_path / "sum")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    pooled = pl.read_csv(tmp_path / "sum" / "pooled.csv")
    assert set(pooled["subset"]) == {"all", "unscheduled"} and pooled.height == 2 * len(names)
    assert set(pooled["event_recall_at_5m"]) == {0.25}                # minimum-notice recall reaches the summary


def test_report_keeps_minimum_notice_recall(monkeypatch):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "pipeline" / "05_report.py"
    spec = importlib.util.spec_from_file_location("report05", path)
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    m = dict.fromkeys(["n_events", "event_recall", "warning_precision", "false_alarms_per_day",
                       "pct_time_in_warning", "lead_median_min"], 1.0) | {"event_recall_at_5m": 0.25}
    monkeypatch.setattr(rep, "event_metrics", lambda *a: m)
    monkeypatch.setattr(rep, "G", {"min_minutes": 2, "bar_seconds": 60})
    df = pl.DataFrame({"time": [T0], "asset": ["a"], "fold": [1], "s": [0.5]})
    ev = pl.DataFrame({"asset": ["a"]})
    assert rep.events_block(df, "s", {("s", 1): 0.1}, ev, ev.head(0), 30)["event_recall_at_5m"] == 0.25


def test_clock_and_recent_scores_by_hand():
    from maic.baselines import clock_score, recent_events_score
    t = [T0 + timedelta(minutes=i) for i in range(4 * 1440)]
    y = [1.0 if (i % 1440) == 600 else 0.0 for i in range(len(t))]     # onset row at 10:00 UTC daily
    df = pl.DataFrame({"time": t, "asset": ["a"] * len(t), "target": y}).with_columns(
        pl.col("time").dt.cast_time_unit("us"))
    tr, te = df.head(3 * 1440), df.tail(1440)
    _, s = clock_score(tr, te, "target", prior=1.0)
    assert s[600] == s.max() and s[600] > 10 * s[0]           # the clock learns the daily time
    ev = pl.DataFrame({"asset": ["a", "b"], "start": [T0 + timedelta(minutes=100)] * 2}).with_columns(
        pl.col("start").dt.cast_time_unit("us"))
    both = pl.concat([df.head(200), df.head(200).with_columns(pl.lit("b").alias("asset"))])
    same = recent_events_score(both, ev, 15, 2, "same")
    other = recent_events_score(both, ev, 15, 2, "other")
    a = both["asset"].to_numpy() == "a"
    assert same[a][101] == 0 and same[a][102] == 1 and same[a][116] == 1 and same[a][117] == 0  # known at 102
    assert other[a][102] == 1 and other[~a][102] == 1


def test_hmm_baseline_survives_nan_and_inf():
    import numpy as np
    from maic.baselines import hmm_score
    rng = np.random.default_rng(0)
    n = 5000
    d = {c: rng.normal(size=n) for c in ["RV_300s", "OFI_300s", "Kyle_lambda_300s", "intensity_300s"]}
    d["Kyle_lambda_300s"][::7] = np.nan
    d["RV_300s"][::11] = np.inf
    d["Kyle_lambda_300s"][::13] = 1e305                     # finite but overflows when squared
    df = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)], "asset": ["a"] * n, **d}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    used, s_tr, s_te = hmm_score(df.head(4000), df.tail(1000), n_seeds=1, n_iter=5, cut_days=0.5)
    assert len(s_tr) == used.height == 721 and np.isfinite(s_te).mean() > 0.5


def test_full_report_runs(tmp_path, features):
    """baselines run + one model run -> pipeline/05_report.py writes all three outputs."""
    import subprocess
    import sys

    import yaml
    ev_cfg = EventConfig(measure="RV_300s", direction="above", quantile=0.95, lookback_minutes=120,
                         min_duration_minutes=2, cooldown_minutes=30, horizon_minutes=15)
    root = str(tmp_path / "store")
    for asset in features["asset"].unique().to_list():
        f = features.filter(pl.col("asset") == asset)
        io.write_asset_table(f, root, "features", asset)
        labels, events = build_event_labels(f, ev_cfg, bar_seconds=10, refresh_minutes=10)
        io.write_asset_table(labels, root, "labels", asset)
        io.write_parquet(events.with_columns(pl.lit(False).alias("start_censored")),
                         io.join(root, "events", f"{asset}.parquet"))
    iso = lambda h: (T0 + timedelta(hours=h)).isoformat()  # noqa: E731
    common = dict(assets=["BTCUSDT", "ETHUSDT", "SOLUSDT"], data_root=root, results_dir=str(tmp_path / "results"),
                  events=ev_cfg, split=SplitConfig(folds=[(iso(0), iso(7), iso(7), iso(12))], embargo_minutes=15),
                  scheduled_windows=[["daily", "03:00", "03:30"]])
    run_experiment(ExperimentConfig(name="v2_baselines", model=ModelConfig(name="none"),
                                    baselines=["clock", "rule:RV_300s:above"], **common))
    run_experiment(ExperimentConfig(name="v2_xgboost_both", feature_groups=["trade", "book", "clock"],
                                    model=ModelConfig(params={"n_estimators": 20, "max_depth": 2}),
                                    validation_days=0, **common))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(ExperimentConfig(name="x", **common).to_dict()))
    script = Path(__file__).resolve().parents[1] / "pipeline" / "05_report.py"
    r = subprocess.run([sys.executable, str(script), "--config", str(cfg_path), "--results", str(tmp_path / "results"),
                        "--n-boot", "5", "--out", str(tmp_path / "rep")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    sc = pl.read_csv(tmp_path / "rep" / "scores_by_series.csv")
    pr = pl.read_csv(tmp_path / "rep" / "paired.csv")
    assert {"v2_xgboost_both", "clock"} <= set(sc["scorer"]) and set(sc["subset"]) == {"all", "unscheduled"}
    assert {"BTCUSDT", "all series"} <= set(sc["group"])
    assert set(pr["baseline"]) == {"clock"} and "verdict" in pr.columns
    assert (tmp_path / "rep" / "report.md").read_text().startswith("# Models vs baselines")
    bu = pl.read_csv(tmp_path / "rep" / "budget.csv")
    assert set(bu["budget_pct"]) == {1.0, 2.0, 5.0} and bu["pct_time_in_warning"].max() < 6


def test_lstm_windows_stay_inside_one_series_and_run(tmp_path, features):
    import numpy as np
    import pytest
    pytest.importorskip("torch")
    from maic.models_seq import SeqData
    t0 = T0
    a = pl.DataFrame({"time": [t0 + timedelta(minutes=i) for i in range(5)], "asset": "a", "x": [1.0, 2, 3, 4, 5]})
    b = pl.DataFrame({"time": [t0 + timedelta(minutes=i) for i in (0, 1, 3)], "asset": "b", "x": [10.0, 20, 40]})
    src = pl.concat([a, b]).with_columns(pl.col("time").dt.cast_time_unit("us"))
    sd = SeqData(src, ["x"], window=3)
    rows = pl.DataFrame({"time": [t0 + timedelta(minutes=1), t0 + timedelta(minutes=3)], "asset": ["b", "b"]}
                        ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    w = sd.windows(sd.positions(rows))[:, :, 0]
    assert np.isnan(w[0, 0]) and w[0, 1] == 10 and w[0, 2] == 20         # no values from series a
    assert w[1, 0] == 20 and np.isnan(w[1, 1]) and w[1, 2] == 40          # the gap stays a gap
    # end to end on the synthetic store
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
    res = run_experiment(ExperimentConfig(
        name="lstm", assets=["BTCUSDT", "ETHUSDT", "SOLUSDT"], data_root=root, results_dir=str(tmp_path / "res"),
        events=ev_cfg, split=SplitConfig(folds=[(iso(0), iso(7), iso(7), iso(12))], embargo_minutes=15),
        feature_groups=["trade", "book", "clock", "relative"], validation_days=0,
        model=ModelConfig(name="lstm", params={"window": 6, "hidden": 8, "epochs": 1, "neg_share": 0.5})))
    m = res["folds"][0]["scores"]["model"]["all"]
    assert m["n"] > 0 and m["pr_auc"] == m["pr_auc"]


def test_hmm_cut_rows_are_not_seen_in_fitting():
    import numpy as np
    from maic.baselines import hmm_score
    rng = np.random.default_rng(1)
    n = 30 * 1440
    d = {c: rng.normal(size=n) for c in ["RV_300s", "OFI_300s", "Kyle_lambda_300s", "intensity_300s"]}
    df = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)], "asset": ["a"] * n, **d}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    used, s_tr, s_te = hmm_score(df.head(25 * 1440), df.tail(5 * 1440), recent_days=20, cut_days=5,
                                 n_seeds=1, n_iter=5)
    assert used["time"].min() >= df["time"][20 * 1440 - 1]        # only the last 5 training days
    assert len(s_tr) == used.height and np.isfinite(s_te).mean() > 0.9
