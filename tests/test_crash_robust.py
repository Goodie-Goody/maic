"""Repeat collapses, refit, empty book, anchored model, live scoring and the warning log."""

import json
import runpy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from maic import io, live
from maic.config import EventConfig, ExperimentConfig, FeatureConfig, ModelConfig, SplitConfig, load_config
from maic.experiment import add_relative_features, run_experiment
from maic.labels.events import stress_labels
from maic.models import ANCHOR, make_model
from tests.minute_store import T0, minute_features, write_store

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ["binance.BTCUSDT", "bybit.ETHUSDT"]


def _iso(d):
    return (T0 + timedelta(days=d)).isoformat()


# ---- labels ----

def _two_dips(repeats, second=1050, drop=None):
    rng = np.random.default_rng(1)
    d = 100 + rng.uniform(0, 10, 2000)
    d[1000:1005] = 1.0
    d[second:second + 5] = 1.0
    valid = np.ones(2000)
    if drop is not None:
        valid[drop] = 0.0
    f = pl.DataFrame({"time": [T0 + timedelta(minutes=i + 1) for i in range(2000)], "book_depth_2bps_min": d,
                      "qc_book_valid_frac": valid}).with_columns(pl.col("time").dt.cast_time_unit("us"))
    cfg = EventConfig(lookback_minutes=600, repeats=repeats)
    lab, ev = stress_labels(f, cfg, 60, min_history_bars=100, refresh_minutes=10, asset="x")
    return lab["target"].to_list(), ev


def test_minutes_before_a_repeat_follow_the_setting():
    calm, ev_c = _two_dips("calm")
    unknown, ev_u = _two_dips("unknown")
    stress, ev_s = _two_dips("stress")
    assert calm[1020:1050] == [0] * 30 and unknown[1020:1050] == [None] * 30 and stress[1020:1050] == [1] * 30
    assert ev_c.equals(ev_u) and ev_c.height == 1 and ev_s.height == 2
    # nothing else changes
    for t in (unknown, stress):
        assert t[:1020] == calm[:1020] and t[1050:] == calm[1050:]


def test_a_first_event_ahead_is_still_a_positive_when_a_repeat_follows():
    t, _ = _two_dips("unknown", second=1010)
    assert t[985:1000] == [1] * 15


def test_a_repeat_right_after_a_gap_is_not_a_sure_start():
    t, ev = _two_dips("stress", drop=1049)
    assert ev["start_censored"].to_list() == [False, True] and t[1030] is None


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        _two_dips("maybe")


# ---- inputs ----

def test_empty_book_reads_as_extreme_only_when_asked():
    n = 3000
    d = np.full(n, 1000.0)
    d[2500] = 0.0
    f = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)], "asset": "a", "book_depth_2bps_min": d,
                      "threshold": np.full(n, 500.0)}).with_columns(pl.col("time").dt.cast_time_unit("us"))
    old = add_relative_features(f, {"book"})
    new = add_relative_features(f, {"book"}, empty_book="floor")
    for c in (ANCHOR, "relbook_depth_2bps_min", "relbook_depth_chg_5m"):
        assert old[c][2500] is None and new[c][2500] < -6
        other = [i for i in range(n) if i not in (2500, 2505, 2515)]        # 5 and 15 minutes later compare with it
        assert old[c][other].equals(new[c][other])
    gap = add_relative_features(f.with_columns(pl.when(pl.int_range(n) == 2500).then(None)
                                               .otherwise(pl.col("book_depth_2bps_min")).alias("book_depth_2bps_min")),
                                {"book"}, empty_book="floor")
    assert gap[ANCHOR][2500] is None                                     # missing stays missing


# ---- anchored model ----

def test_anchored_model_keeps_rising_where_plain_trees_stop():
    rng = np.random.default_rng(0)
    n = 20000
    z, v = rng.normal(0.8, 0.4, n), rng.normal(0, 1, n)
    z = np.maximum(z, -0.3)
    y = (rng.random(n) < 1 / (1 + np.exp(3 + 2.5 * z - 0.6 * v))).astype(int)
    X = np.column_stack([v, z])
    q = np.column_stack([np.zeros(6), [0.5, 0.0, -0.3, -1.0, -3.0, -14.0]])
    p = {"n_estimators": 60}
    plain = make_model("xgboost", p).fit(X, y).predict_proba(q)[:, 1]
    anch = make_model("xgboost_anchored", p, feature_names=["v", ANCHOR]).fit(X, y).predict_proba(q)[:, 1]
    assert plain[2] == plain[5]                                          # flat beyond the training range
    assert (np.diff(anch) > 0).all()                                     # strictly rising, no ties
    assert np.isfinite(make_model("xgboost_anchored", p, feature_names=["v", ANCHOR]).fit(X, y)
                       .predict_proba(np.array([[0.0, np.nan]]))).all()


def test_anchored_model_needs_its_input():
    with pytest.raises(ValueError, match=ANCHOR):
        make_model("xgboost_anchored", feature_names=["v"])


# ---- experiment + live ----

def _cfg(tmp, **kw):
    base = dict(name="r3", assets=ASSETS, data_root=str(tmp / "store"), results_dir=str(tmp / "res"),
                features=FeatureConfig(bar_seconds=60), events=EventConfig(repeats="unknown"), warning_min_minutes=2,
                validation_days=4, feature_groups=["trade", "book", "clock", "relative"], refit_full=True,
                empty_book="floor", model_or_rule=True, save_models=True, baselines=["depth_vs_threshold"],
                model=ModelConfig("xgboost_anchored", {"n_estimators": 40}),
                split=SplitConfig([(_iso(0), _iso(18), _iso(18), _iso(24))]))
    return ExperimentConfig(**{**base, **kw})


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("crash")
    cfg = _cfg(tmp)
    write_store(cfg.data_root, ASSETS, events=cfg.events)
    res = run_experiment(cfg)
    feats = pl.concat([minute_features(a, seed=k) for k, a in enumerate(ASSETS)])
    b = live.load_bundle(str(tmp / "res" / "r3" / "fold_1" / "model.joblib"))
    return tmp, cfg, res, feats, b


def test_run_scores_both_and_refits_on_the_last_month(run):
    tmp, cfg, res, _, b = run
    f = res["folds"][0]
    assert "errors" not in f and {"model", "model_or_rule", "depth_vs_threshold"} <= set(f["scores"])
    once = run_experiment(replace(cfg, name="norefit", refit_full=False, save_models=False))["folds"][0]
    assert once["model"]["cut"] == f["model"]["cut"]                       # the cut never sees the refit
    a, c = (pl.read_parquet(tmp / "res" / n / "fold_1" / "scores.parquet")["model"] for n in ("r3", "norefit"))
    assert not a.equals(c)


def test_live_scores_equal_the_experiment(run):
    tmp, _, _, feats, b = run
    want = pl.read_parquet(tmp / "res" / "r3" / "fold_1" / "scores.parquet")
    j = want.join(live.score_minutes(b, feats), on=["asset", "time"], suffix="_live")
    assert j.height == want.height
    for x, y in (("model", "model_live"), ("model_or_rule", "model_or_rule_live"), ("depth_vs_threshold", "depth_rule")):
        assert np.allclose(j[x].to_numpy(), j[y].to_numpy(), atol=1e-6)


def test_live_scores_and_alarms_do_not_see_the_future(run):
    *_, feats, b = run
    cut = T0 + timedelta(days=20, hours=7, minutes=13)
    full, part = live.score_minutes(b, feats), live.score_minutes(b, feats.filter(pl.col("time") <= cut))
    assert full.filter(pl.col("time") <= cut).equals(part)
    a, c = live.find_alarms(b, full), live.find_alarms(b, part)
    assert c.height and a.filter(pl.col("fire_time") <= cut).equals(c)
    assert set(a["cut_source"]) == {"training", "rolling"}


def test_live_scores_minutes_the_study_drops(run):
    *_, feats, b = run
    s = live.score_minutes(b, feats)
    last = s.filter(pl.col("time") == s["time"].max())
    assert last["model"].is_not_null().all()                             # its outcome is not known yet
    zero = feats.filter(pl.col("book_depth_2bps_min") == 0).select("asset", "time")
    assert s.join(zero, on=["asset", "time"])["model"].is_not_null().all()


def test_budget_cut_uses_only_earlier_days():
    n = 10 * 1440
    s = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)], "asset": "a", "eligible": True,
                      "model": np.arange(n, dtype=float)})
    c = live.daily_cuts(s, "model", 1.0)
    first = int(T0.timestamp()) // 86400
    # 80% of seven days is reached after six days
    assert c["day"].to_list() == [first + k for k in (6, 7, 8, 9)]
    assert c.filter(pl.col("day") == first + 8)["cut"][0] == np.quantile(np.arange(1440, 8 * 1440), 0.99,
                                                                         method="inverted_cdf")


def test_bundle_from_another_xgboost_is_refused(run, tmp_path):
    b = {k: v for k, v in run[4].items() if k != "id"}
    live.save_bundle({**b, "versions": {**b["versions"], "xgboost": "0.0"}}, str(tmp_path / "x.joblib"))
    with pytest.raises(RuntimeError, match="0.0"):
        live.load_bundle(str(tmp_path / "x.joblib"))


def test_ledger_only_grows_and_ignores_rewritten_history(tmp_path):
    p = tmp_path / "ledger.jsonl"
    t = lambda m: T0 + timedelta(minutes=m)  # noqa: E731
    al = lambda *ms: pl.DataFrame({"asset": "a", "fire_time": [t(m) for m in ms], "score": 0.9, "cut": 0.5,  # noqa: E731
                                   "cut_source": "rolling"})
    sc = lambda m: pl.DataFrame({"asset": ["a"], "time": [t(m)]})  # noqa: E731
    assert live.append_run(p, "id", "model", sc(100), al(50), now=t(101))["new_alarms"] == 1
    before = p.read_text()
    r = live.append_run(p, "id", "model", sc(200), al(20, 50, 150), now=t(201))
    assert r["new_alarms"] == 1 and r["revised_ignored"] == 1
    assert p.read_text().startswith(before)
    assert live.append_run(p, "other", "model", sc(200), al(20), now=t(201))["new_alarms"] == 1
    assert live.append_run(p, "id", "model", sc(150), al(), now=t(300))["covered_to"]["a"] == t(200).isoformat()


def test_outcomes_tell_repeats_from_false_alarms():
    rng = np.random.default_rng(2)
    n = 6 * 1440
    d = 100 + rng.uniform(0, 10, n)
    s = 5 * 1440
    d[s:s + 3] = 1.0
    d[s + 45:s + 48] = 1.0
    valid = np.ones(n)
    valid[s + 300] = 0.0
    f = pl.DataFrame({"time": [T0 + timedelta(minutes=i + 1) for i in range(n)], "asset": "a.B",
                      "book_depth_2bps_min": d, "qc_book_valid_frac": valid}
                     ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    at = lambda i: T0 + timedelta(minutes=i + 1)  # noqa: E731
    q = {s - 10: "event", s + 20: "repeat", s + 100: "false", s + 280: "unknown", n - 5: "pending"}
    led = [{"type": "alarm", "bundle": "b", "score": "model", "asset": "a.B", "fire_time": at(i).isoformat(),
            "value": 1.0, "cut": 0.5, "cut_source": "rolling",
            "logged_at": (at(i) + timedelta(minutes=1 if k else 60)).isoformat()} for k, i in enumerate(q)]
    r = live.resolve(led, f, ExperimentConfig(features=FeatureConfig(bar_seconds=60)))
    assert r["outcome"].to_list() == list(q.values())
    assert r["late"].to_list() == [True, False, False, False, False]


def test_reads_the_public_feature_layout_and_drops_outages(tmp_path):
    f = minute_features("okx.BTCUSDT", days=2).drop("asset", "venue", "symbol").with_columns(
        pl.when(pl.int_range(pl.len()) == 5).then(30).otherwise(0).alias("qc_book_outage_s"))
    for (day,), g in f.group_by(pl.col("time").dt.date()):
        io.write_parquet(g, str(tmp_path / "spot" / "okx" / "BTCUSDT" / f"{day}.parquet"))
    r = live.read_minutes(str(tmp_path), "okx.BTCUSDT")
    assert r.height == 2880 and r["time"].is_sorted() and r["qc_book_valid_frac"][5] == 0
    assert set(r["asset"]) == {"okx.BTCUSDT"}


def test_freeze_then_nightly_run_resolve_and_compare(run, monkeypatch, capsys):
    tmp, cfg, *_ = run
    fz = runpy.run_path(str(ROOT / "pipeline/04c_freeze.py"))["freeze"]
    a, b = str(tmp / "frozen" / "a.joblib"), str(tmp / "frozen" / "b.joblib")
    fz(cfg, _iso(18), a)
    fz(replace(cfg, model=ModelConfig("xgboost", {"n_estimators": 20})), _iso(18), b)
    with pytest.raises(FileExistsError):
        fz(cfg, _iso(18), a)
    with pytest.raises(ValueError, match="last 2 days"):
        fz(cfg, _iso(40), str(tmp / "frozen" / "c.joblib"))

    def cli(*args):
        monkeypatch.setattr("sys.argv", ["19_live.py", *args])
        runpy.run_path(str(ROOT / "pipeline/19_live.py"), run_name="__main__")

    common = ["--root", cfg.data_root, "--out", str(tmp / "live")]
    cli("score", "--bundle", a, *common)
    lines = (tmp / "live" / "ledger.jsonl").read_text().splitlines()
    cli("score", "--bundle", a, *common)                                 # the same night twice: nothing new
    again = (tmp / "live" / "ledger.jsonl").read_text().splitlines()
    assert again[:-1] == lines and json.loads(again[-1])["new_alarms"] == 0 and len(lines) > 5
    cli("resolve", "--bundle", a, *common)
    out = pl.read_csv(next((tmp / "live").glob("outcomes_*.csv")))
    assert out["late"].all() and "event" in set(out["outcome"])
    cli("compare", "--bundle", a, "--versus", b, "--root", cfg.data_root, "--start", _iso(18), "--end", _iso(24))
    assert "model - versus" in capsys.readouterr().out


# ---- configs + case study ----

def test_v3_configs_differ_from_v2_only_as_designed():
    v2 = load_config(ROOT / "configs/v2_xgboost_both_rel.yaml")
    r = [load_config(ROOT / f"configs/v3/xgboost_r{k}.yaml") for k in range(4)]
    assert not (v2.refit_full or v2.model_or_rule or v2.save_models)
    assert (v2.events.repeats, v2.empty_book) == ("calm", "missing")
    assert [(c.refit_full, c.empty_book, c.model.name) for c in r] == [
        (False, "missing", "xgboost"), (True, "missing", "xgboost"), (True, "floor", "xgboost"),
        (True, "floor", "xgboost_anchored")]
    for c in r:
        assert c.split == v2.split and c.events == replace(v2.events, repeats="unknown")
        assert c.labels_dir == "labels_repeats_unknown" and c.feature_line_labels_dir == "labels"
    s = load_config(ROOT / "configs/v3/stress_xgboost_r3.yaml")
    assert s.events.repeats == "stress" and s.model.name == "xgboost_anchored"


def test_new_labels_are_written_where_the_runs_read_them():
    lab = load_config(ROOT / "configs/v3/labels.yaml")
    script = (ROOT / "pipeline/20_crash_robust.sh").read_text(encoding="utf-8")
    assert "labels.yaml --variants repeats_unknown repeats_stress" in script
    for run, variant in (("xgboost_r3", "repeats_unknown"), ("stress_xgboost_r3", "repeats_stress")):
        c = load_config(ROOT / f"configs/v3/{run}.yaml")
        assert c.labels_dir == f"{lab.labels_dir}_{variant}" and c.events_dir == f"{lab.events_dir}_{variant}"
        assert c.events == replace(lab.events, **lab.label_variants[variant])


def test_case_study_counts_only_warnings_that_held():
    lead = runpy.run_path(str(ROOT / "pipeline/08_case_study.py"))["warned_lead"]
    start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    on = lambda *m: pl.DataFrame({"time": [start - timedelta(minutes=k) for k in range(40, 0, -1)],  # noqa: E731
                                  "w": [k in m for k in range(40, 0, -1)]})
    assert lead(on(10), "w", start, 30, 2) is None
    assert lead(on(20, 11, 10), "w", start, 30, 2) == 10
    assert lead(on(31, 30), "w", start, 30, 2) == 30
    assert lead(on(10), "w", start, 30, 1) == 10
