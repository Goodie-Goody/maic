from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from maic.partb import add_proxies, burst_bars, day_bars, match_events, regularize

T0 = datetime(2022, 11, 8, tzinfo=timezone.utc)


def _trades(rows):
    return pl.DataFrame(rows, schema=["time", "price", "qty", "is_buyer_maker"], orient="row").with_columns(
        pl.col("time").dt.cast_time_unit("us"))


def test_bursts_by_hand():
    t1, t2 = T0 + timedelta(seconds=5), T0 + timedelta(seconds=7)
    tr = _trades([(t1, 100.0, 1.0, False), (t1, 100.1, 1.0, False), (t1, 100.2, 1.0, False),   # one buy sweeping 3 levels
                  (t2, 100.0, 2.0, True),                                                        # one sell, one level
                  (T0 + timedelta(seconds=70), 100.0, 1.0, False)])                             # next minute
    b = burst_bars(tr)
    first = b.row(0, named=True)
    assert first["time"] == T0 + timedelta(minutes=1) and first["n_bursts"] == 2
    assert np.isclose(first["sweep_bps"], np.log(100.2 / 100.0) * 1e4)
    assert np.isclose(first["sweep_usdt"], 100 + 100.1 + 100.2 + 200)


def test_proxies_and_quiet_minutes():
    tr = _trades([(T0 + timedelta(seconds=1), 100.0, 1.0, False), (T0 + timedelta(seconds=1), 101.0, 1.0, False),
                  (T0 + timedelta(minutes=3, seconds=2), 100.5, 1.0, True)])
    b = add_proxies(regularize(day_bars(tr)))
    assert b.height == 4                                               # minutes 1..4 on a full grid
    quiet = b.filter(pl.col("quote_volume") == 0)
    assert quiet["amihud_bps_per_m"].null_count() == quiet.height and quiet["sweep_bps_per_m"].null_count() == quiet.height
    m1 = b.row(0, named=True)
    assert np.isclose(m1["sweep_bps_per_m"], np.log(101 / 100) * 1e4 / 201 * 1e6)


def test_match_events():
    s = lambda mins: np.array([np.datetime64("2025-07-01T00:00") + np.timedelta64(m, "m") for m in mins])  # noqa: E731
    r = match_events(s([0, 100, 200, 300]), s([3, 104, 260]), tol_minutes=5)
    assert r["recall"] == 0.5 and np.isclose(r["precision"], 2 / 3) and np.isclose(r["f1"], 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))


def test_month_bars_and_features_end_to_end(tmp_path):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    from maic import io
    from maic.config import FeatureConfig
    spec = importlib.util.spec_from_file_location("p12", Path(__file__).parents[1] / "pipeline" / "12_partb_bars.py")
    p12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p12)
    rng = np.random.default_rng(0)
    root = str(tmp_path)
    for ym, start in (("2025-01", datetime(2025, 1, 30, tzinfo=timezone.utc)),
                      ("2025-02", datetime(2025, 2, 1, tzinfo=timezone.utc))):
        n = 5000
        secs = np.sort(rng.integers(0, 2 * 86400, n))
        tr = pl.DataFrame({"trade_id": np.arange(n) + (0 if ym == "2025-01" else n),
                           "time": [start + timedelta(seconds=int(s)) for s in secs],
                           "price": 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n))),
                           "qty": rng.exponential(1, n), "is_buyer_maker": rng.random(n) < 0.5}
                          ).with_columns(pl.col("time").dt.cast_time_unit("us"))
        io.write_parquet(tr, io.join(root, "binance_history", "trades", "BTCUSDT", f"{ym}.parquet"))
        msg = p12.month_bars(root, "BTCUSDT", ym, 60, 0.5)
        assert msg.startswith("[ok]") and "5,000 trades" in msg, msg
    cfg = SimpleNamespace(features=FeatureConfig(bar_seconds=60, windows_s=(60, 300)))
    msg = p12.features(cfg, root, "BTCUSDT", 60)
    assert msg.startswith("[ok]"), msg
    f = io.read_asset_table(root, "binance_history/features", "binance.BTCUSDT")
    gaps = f["time"].diff().drop_nulls().unique().to_list()
    assert gaps == [timedelta(minutes=1)]                       # one regular grid across both months
    assert {"OFI_60s", "RV_300s", "amihud_bps_per_m", "sweep_bps_per_m"} <= set(f.columns)
    assert f["sweep_bps_per_m"].drop_nulls().min() >= 0


def test_surge_candidates():
    from maic.partb import add_surge_candidates
    b = pl.DataFrame({"n_buy": [3, 0], "n_sell": [1, 0], "quote_volume": [500.0, 0.0], "v_buy": [4.0, 0.0],
                      "v_sell": [1.0, 0.0], "close": [100.0, 100.0]})
    c = add_surge_candidates(b)
    assert c["trades_per_min"].to_list() == [4.0, None] and c["usdt_per_min"].to_list() == [500.0, None]
    assert c["one_sided_usdt_per_min"].to_list() == [300.0, None]


def test_state_rule_points_the_right_way_for_above_targets():
    from dataclasses import replace

    from maic.config import EventConfig, ExperimentConfig
    from maic.experiment import score_baselines
    df = pl.DataFrame({"measure": [1.0, 5.0, 20.0], "threshold": [10.0, 10.0, 10.0], "target": [0, 0, 1]})
    for direction, best in (("above", 2), ("below", 0)):
        cfg = ExperimentConfig(name="x", baselines=["depth_vs_threshold"],
                               events=replace(EventConfig(), direction=direction))
        _, _, te = score_baselines(cfg, df, df, None)["depth_vs_threshold"]
        assert int(np.argmax(te)) == best                     # highest score = furthest past the line
