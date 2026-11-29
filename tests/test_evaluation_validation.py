"""B3 (lead time per asset, predictions carry time+asset), B5 (no self in cross-asset),
B6 (join on time), plus metrics and bootstrap sanity."""

from datetime import timedelta

import numpy as np
import polars as pl
import pytest

from maic.evaluate.bootstrap import block_bootstrap
from maic.evaluate.metrics import classification_metrics, event_metrics, lead_time, warnings_table
from maic.models import prediction_table
from maic.validation import cohens_kappa, cross_asset_reference, drawdown_flag, kappa_joined
from tests.conftest import T0, grid


def two_asset_predictions():
    n = 360  # one hour of 10 s bars
    eth_prob = np.zeros(n); eth_prob[100:] = 0.9       # ETH warns from bar 100
    btc_prob = np.zeros(n)                             # BTC never warns
    return pl.concat([grid("BTCUSDT", n, prob=btc_prob), grid("ETHUSDT", n, prob=eth_prob)]).sort("time")


def test_prediction_table_requires_time_and_asset():
    idx = grid("BTCUSDT", 5)
    t = prediction_table(idx, np.ones(5), np.full(5, .3), "xgboost", 1)
    assert {"time", "asset", "y_true", "prob"} <= set(t.columns)
    with pytest.raises(ValueError):
        prediction_table(idx, np.ones(4), np.full(5, .3), "xgboost", 1)


def test_lead_time_is_per_asset():
    pred = two_asset_predictions()
    ref = T0 + timedelta(seconds=10 * 300)
    assert lead_time(pred, "BTCUSDT", ref, 60, 0.85) is None          # v1 would have used ETH's warning
    lt = lead_time(pred, "ETHUSDT", ref, 60, 0.85, min_minutes=2)
    # ETH prob > .85 from bar 101's timestamp; sustained 2 min -> fires 110 s later
    expected = (300 - 101) * 10 / 60 - (120 - 10) / 60
    assert lt == pytest.approx(expected)


def test_warning_continuity_is_in_minutes_not_rows():
    n = 60
    p = np.zeros(n); p[10:16] = 0.9                    # 6 bars = 60 s above threshold
    w = warnings_table(grid("X", n, prob=p), 0.85, min_minutes=2, bar_seconds=10)
    assert w.is_empty()                                # 60 s < 2 min, so no warning


def test_event_metrics_count_false_alarms():
    pred = two_asset_predictions()
    events = pl.DataFrame({"asset": ["ETHUSDT"], "start": [T0 + timedelta(seconds=10 * 120)],
                           "end": [T0 + timedelta(seconds=10 * 150)], "duration_s": [300.0]}).with_columns(
        pl.col("start", "end").dt.cast_time_unit("us"))
    m = event_metrics(pred, events, horizon_minutes=5, threshold=0.85, bar_seconds=10)
    assert m["n_events"] == 1 and m["events_detected"] == 1
    assert m["warning_precision"] == 1.0 and m["false_alarms_per_day"] == 0


def test_cross_asset_reference_excludes_the_asset_itself():
    df = pl.concat([grid("BTCUSDT", 3, s=[True, False, True]),
                    grid("ETHUSDT", 3, s=[False, False, True]),
                    grid("SOLUSDT", 3, s=[False, False, False])])
    ref = cross_asset_reference(df, "s").sort("asset", "time")
    btc = ref.filter(pl.col("asset") == "BTCUSDT")["others_flag"].to_list()
    assert btc == [False, False, True]                 # bar 0: only BTC itself was stressed
    v1_style = df.group_by("time").agg(pl.col("s").any()).sort("time")["s"].to_list()
    assert v1_style[0] is True                         # v1 counted BTC as its own validator


def test_validators_join_on_time_not_position():
    a = grid("BTCUSDT", 100, x=[i % 2 == 0 for i in range(100)])
    b = a.rename({"x": "y"}).filter(pl.col("time") != a["time"][10])   # one bar missing
    res = kappa_joined(a, b, "x", "y")
    assert res["kappa"] == pytest.approx(1.0) and res["n"] == 99
    n = min(a.height, b.height)                        # v1: truncate and compare by position
    v1 = cohens_kappa(a["x"].to_numpy()[:n], b["y"].to_numpy()[:n])
    assert v1 < 0                                      # everything after the hole is misaligned


def test_drawdown_lookback_is_clock_time():
    n = 6 * 360  # 6 hours of 10 s bars
    price = np.full(n, 100.0); price[0] = 200.0
    d = drawdown_flag(grid("BTCUSDT", n, close=price), lookback_hours=1, drawdown=0.05)
    flags = d["drawdown_flag"].to_numpy()
    assert flags[1] and flags[300]                     # within 1 h of the 200 peak
    assert not flags[400]                              # more than 1 h later the peak is forgotten


def test_metrics_and_bootstrap_sanity():
    rng = np.random.default_rng(0)
    n = 4000
    y = (rng.random(n) < 0.1).astype(int)
    p = np.clip(y * 0.6 + rng.random(n) * 0.5, 0, 1)
    m = classification_metrics(y, p)
    assert m["pr_auc"] > m["base_rate"]
    df = grid("BTCUSDT", n, y=y, p=p)
    res = block_bootstrap(df, lambda d: classification_metrics(d["y"], d["p"])["pr_auc"],
                          block_minutes=30, n_boot=50)
    assert res["ci_low"] <= res["estimate"] <= res["ci_high"]
