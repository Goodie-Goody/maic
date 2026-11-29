"""OKX lock box, input sets (trade / book / both), rule baselines, downward events."""

import numpy as np
import polars as pl
import pytest

from maic.baselines import combined_rule, threshold_rule
from maic.config import EventConfig, ExperimentConfig
from maic.experiment import apply_lock_box, feature_columns
from maic.labels.events import detect_events
from tests.conftest import grid


def table():
    n = 50
    return pl.concat([
        grid("binance.BTCUSDT", n, venue=["binance"] * n, RV_300s=np.ones(n), book_depth_10bps_min=np.ones(n)),
        grid("okx.BTCUSDT", n, venue=["okx"] * n, RV_300s=np.ones(n), book_depth_10bps_min=np.ones(n)),
    ])


def test_lock_box_hides_okx_unless_unlocked():
    df = table()
    assert set(apply_lock_box(ExperimentConfig(), df)["venue"].unique()) == {"binance"}
    assert set(apply_lock_box(ExperimentConfig(unlock_holdout=True), df)["venue"].unique()) == {"binance", "okx"}


def test_feature_groups_pick_the_right_inputs():
    df = table()
    assert feature_columns(ExperimentConfig(feature_groups=["trade"]), df) == ["RV_300s"]
    assert feature_columns(ExperimentConfig(feature_groups=["book"]), df) == ["book_depth_10bps_min"]
    assert set(feature_columns(ExperimentConfig(), df)) == {"RV_300s", "book_depth_10bps_min"}
    with pytest.raises(ValueError):
        feature_columns(ExperimentConfig(feature_groups=["news"]), df)


def test_rules_trade_book_and_combined():
    rng = np.random.default_rng(0)
    n = 3000
    rv = rng.random(n); depth = rng.random(n)
    y = ((rv > 0.8) & (depth < 0.2)).astype(int)        # stress only when BOTH happen
    df = pl.DataFrame({"RV": rv, "depth": depth, "target": y})
    tr, te = df[:2000], df[2000:]
    p_rv, _ = threshold_rule(tr, te, "RV", direction="above")
    p_d, _ = threshold_rule(tr, te, "depth", direction="below")
    p_both, cuts = combined_rule(tr, te, [["RV", "above"], ["depth", "below"]])
    from sklearn.metrics import f1_score
    yt = te["target"].to_numpy()
    assert f1_score(yt, p_both) > max(f1_score(yt, p_rv), f1_score(yt, p_d)) + 0.2
    assert cuts[0] > 0.6 and cuts[1] < 0.4


def test_depth_collapse_events_go_downward():
    n = 3000
    depth = np.full(n, 100.0) + np.random.default_rng(1).normal(0, 1, n)
    depth[2500:2520] = 10.0                                  # collapse for 20 bars
    df = grid("binance.BTCUSDT", n, bar_seconds=60, book_depth_10bps_min=depth)
    cfg = EventConfig(measure="book_depth_10bps_min", direction="below", quantile=0.01,
                      lookback_minutes=1440, min_duration_minutes=5, cooldown_minutes=60)
    _, events = detect_events(df, cfg, bar_seconds=60, refresh_minutes=60)
    starts = events["start"].to_list()
    assert df["time"][2500] in starts
