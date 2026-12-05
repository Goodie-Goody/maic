"""Money simulation: hand-checked cases for the cost walk, the policy and the warning rules."""

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from maic.money_sim import (N_SLICES, circular_shift, foresight, make_orders, persist, run_policy,
                            slice_costs, walk_cost_bps, warn_at_slices)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
FLAT = np.array([[100.0, 200, 500, 1000, 2500]])        # 100 USDT per bps, starting at 0 bps


def test_walk_cost_by_hand():
    # half-spread 0: D(x) = 100 x, so an order of q fills up to x* = q/100, average x*/2
    assert np.isclose(walk_cost_bps(np.array([100.0]), np.array([0.0]), FLAT)[0], 0.5)
    assert np.isclose(walk_cost_bps(np.array([1000.0]), np.array([0.0]), FLAT)[0], 5.0)
    # half-spread 1 bps, 300 USDT within 2 bps: D goes 0 -> 300 between 1 and 2 bps
    d = np.array([[0.0, 300, 300, 300, 300]])
    assert np.isclose(walk_cost_bps(np.array([300.0]), np.array([1.0]), d)[0], 1.5)
    # bigger than the book -> did not fit; beyond reach (NaN band) -> did not fit
    assert np.isnan(walk_cost_bps(np.array([3000.0]), np.array([0.0]), FLAT)[0])
    part = np.array([[100.0, 200, np.nan, np.nan, np.nan]])
    assert np.isnan(walk_cost_bps(np.array([250.0]), np.array([0.0]), part)[0])
    assert np.isclose(walk_cost_bps(np.array([200.0]), np.array([0.0]), part)[0], 1.0)
    assert walk_cost_bps(np.array([0.0]), np.array([0.5]), FLAT)[0] == 0


def test_cost_grows_with_size():
    q = np.array([50.0, 100, 400, 900])
    c = walk_cost_bps(q, np.full(4, 0.3), np.repeat(FLAT, 4, axis=0))
    assert np.all(np.diff(c) > 0)


def test_policy_dumps_the_rest_at_first_warning():
    n = 2
    costs = {"c1": np.full((n, N_SLICES), 1.0), "cdump": np.full((n, N_SLICES), 4.0),
             "mid": np.full((n, N_SLICES), 100.0)}
    warn = np.zeros((n, N_SLICES), bool)
    warn[1, 2] = warn[1, 4] = True
    r = run_policy(costs, warn, np.array([1, -1]))
    assert r["dump_slice"].tolist() == [6, 2]
    assert np.isclose(r["impact_bps"][0], 1.0)                      # plain TWAP
    assert np.isclose(r["impact_bps"][1], 2 / 6 * 1 + 4 / 6 * 4)   # 2 slices, then 4/6 at once
    assert np.isclose(r["shortfall_bps"][0], 1.0)                   # flat mid: shortfall = impact


def test_shortfall_sign_for_sells():
    costs = {"c1": np.zeros((1, N_SLICES)), "cdump": np.zeros((1, N_SLICES)),
             "mid": np.array([[100.0, 99, 99, 99, 99, 99]])}
    r = run_policy(costs, np.zeros((1, N_SLICES), bool), np.array([-1]))
    assert r["shortfall_bps"][0] > 0                                # selling into a falling mid costs


def _minutes(w, asset="a.X", start=T0):
    return pl.DataFrame({"asset": [asset] * len(w), "time": [start + timedelta(minutes=i) for i in range(len(w))],
                         "w": w}).with_columns(pl.col("time").dt.cast_time_unit("us"))


def test_persist_needs_two_minutes_and_restarts_after_gap():
    d = _minutes([True, True, True, False, True, True])
    assert persist(d, 2)["w"].to_list() == [False, True, True, False, False, True]
    gap = pl.concat([_minutes([True]), _minutes([True, True], start=T0 + timedelta(minutes=5))])
    assert persist(gap, 2)["w"].to_list() == [False, False, True]


def test_warning_is_read_from_the_latest_finished_minute():
    w = _minutes([False] * 10 + [True] + [False] * 30)
    orders = pl.DataFrame({"asset": ["a.X"], "order_id": [0], "fold": [1], "side": [1],
                           "arrival": [T0 + timedelta(minutes=5, seconds=59)]}
                          ).with_columns(pl.col("arrival").dt.cast_time_unit("us"))
    m = warn_at_slices(orders, w)
    # slices at 5:59, 10:59, 15:59 ...; the 10:00 minute warns, read at 10:59
    assert m.tolist() == [[False, True, False, False, False, False]]


def test_orders_are_reproducible_and_inside_windows():
    win = [(1, T0, T0 + timedelta(days=10))]
    a, b = make_orders("x.BTC", win, seed=3), make_orders("x.BTC", win, seed=3)
    assert a.equals(b) and 800 < a.height < 1150                     # ~960 expected
    assert a["arrival"].max() <= T0 + timedelta(days=10) - timedelta(minutes=25)
    assert abs((a["side"] == 1).mean() - 0.5) < 0.06


def test_slice_costs_join_and_fit():
    secs = 40 * 60
    ph = pl.DataFrame({"time": [T0 + timedelta(seconds=i) for i in range(secs)], "valid": [True] * secs,
                       "crossed": [False] * secs, "mid": [100.0] * secs, "spread_bps": [0.0] * secs,
                       **{f"{s}_{k}": [float(v)] * secs for s in ("bid", "ask")
                          for k, v in zip((1, 2, 5, 10, 25), FLAT[0])}}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    orders = pl.DataFrame({"asset": ["a"] * 2, "order_id": [0, 1], "fold": [1, 1], "side": [1, -1],
                           "arrival": [T0 + timedelta(seconds=10), T0 + timedelta(minutes=20)]}
                          ).with_columns(pl.col("arrival").dt.cast_time_unit("us"))
    c = slice_costs(orders, ph, size=600.0)
    assert c["fit"].tolist() == [True, False]          # 2nd order runs past the photos
    assert np.allclose(c["c1"][0], 0.5) and np.isclose(c["cdump"][0, 0], 3.0)


def test_placebo_keeps_share_and_foresight_sees_events():
    w = _minutes([True] * 10 + [False] * 90).with_columns(pl.lit(1).alias("fold"))
    s = circular_shift(w, seed=1)
    assert s["w"].sum() == 10 and not s["w"].equals(w["w"])
    ev = pl.DataFrame({"asset": ["a.X"], "start": [T0 + timedelta(minutes=50)]}
                      ).with_columns(pl.col("start").dt.cast_time_unit("us"))
    f = foresight(w.select("asset", "time"), ev, 30)["w"].to_numpy()
    assert f[20:50].all() and not f[19] and not f[50]          # start in (T, T+30]


def test_script_warnings_and_summary_run():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("ms", Path(__file__).parents[1] / "pipeline" / "09_money_sim.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    rng = np.random.default_rng(0)
    n = 3 * 1440
    df = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)] * 2,
                       "asset": ["v.A"] * n + ["w.B"] * n, "fold": [1] * n + [1] * n,
                       "XGBoost": rng.random(2 * n), "State rule": rng.random(2 * n)}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    ev = pl.DataFrame({"asset": ["v.A"], "start": [T0 + timedelta(hours=5)]}).with_columns(
        pl.col("start").dt.cast_time_unit("us"))
    pol = ms.build_warnings(df, {"XGBoost": {1: 0.9}, "State rule": {1: 0.95}},
                            {"XGBoost": "XGBoost", "State rule": "State rule"}, ev, 30, 2, 0)
    assert {"XGBoost", "XGBoost @2%", "Random (placebo)", "Perfect foresight", "State rule @5%"} <= set(pol)
    assert abs(pol["XGBoost"]["w"].mean() - 0.01) < 0.01           # 2-minute hold on a 10% raw rate
    rows = []
    for a in ("v.A", "w.B"):
        o = make_orders(a, [(1, T0, T0 + timedelta(days=3))], seed=0)
        for p in ("TWAP", "XGBoost", "State rule", "Random (placebo)"):
            rows.append(o.with_columns(pl.lit(p).alias("policy"), pl.lit(50).alias("size_pct"),
                                       pl.Series("impact_bps", rng.random(o.height) + (p == "TWAP")),
                                       pl.Series("shortfall_bps", rng.random(o.height)),
                                       pl.Series("dump_slice", rng.integers(0, 7, o.height)),
                                       pl.Series("unscheduled", rng.random(o.height) < 0.7),
                                       pl.Series("met_event", rng.random(o.height) < 0.2)))
    s = ms.summarise(pl.concat(rows).select("asset", "order_id", "fold", "arrival", "side", "unscheduled",
                                            "met_event", "size_pct", "policy", "impact_bps", "shortfall_bps",
                                            "dump_slice"),
                     [("XGBoost", "State rule"), ("XGBoost", "Random (placebo)")], 50, 0)
    top = s.filter((pl.col("group") == "all series") & (pl.col("subset") == "all") & (pl.col("orders") == "all")
                   & (pl.col("side") == "all"))
    assert set(top["policy"]) == {"XGBoost", "State rule", "Random (placebo)", "XGBoost minus State rule",
                                  "XGBoost minus Random (placebo)"}
    x = top.filter(pl.col("policy") == "XGBoost").row(0, named=True)
    assert 0.8 < x["save_bps"] < 1.2 and x["ci_low"] < x["save_bps"] < x["ci_high"]


# ---------------------------------------------------------------- round 2
from maic.money_sim import resilient_cost, schedule  # noqa: E402


def _w(*slots, M=61):
    w = np.zeros((1, M), bool)
    for m in slots:
        w[0, m] = True
    return w


def test_schedules_by_hand():
    none = np.zeros((1, 61), bool)
    for r in ("dump", "speed", "bump2", "pause"):
        q = schedule(r, none)[0]
        assert np.allclose(q[[0, 5, 10, 15, 20, 25]], 1 / 6) and np.isclose(q.sum(), 1)   # = TWAP
    w = _w(10)
    assert np.allclose(schedule("dump", w)[0][[0, 5, 10]], [1 / 6, 1 / 6, 4 / 6])
    sp = schedule("speed", w)[0]
    assert np.allclose(sp[[0, 5, 10, 11, 12, 13]], 1 / 6) and sp[14:].sum() == 0
    b = schedule("bump2", _w(0, 5))[0]
    assert np.allclose(b[[0, 5, 10, 15]], [2 / 6, 2 / 6, 1 / 6, 1 / 6]) and b[16:].sum() == 0
    p = schedule("pause", _w(0, 5, 10))[0]
    assert p[[0, 5, 10]].sum() == 0 and np.allclose(p[[15, 20, 25, 30, 35, 40]], 1 / 6)
    stuck = schedule("pause", _w(*range(0, 60, 5)))[0]
    assert np.isclose(stuck[60], 1) and np.isclose(stuck.sum(), 1)                         # all at the cap


def _book(n=1, M=61):
    return {"h": np.zeros((n, M)), "depth": np.tile(FLAT[0], (n, M, 1)), "valid": np.ones((n, M), bool),
            "mid": np.full((n, M), 100.0)}


def test_refill_makes_fast_trading_cost_more():
    twap = schedule("speed", np.zeros((1, 61), bool))
    fast = schedule("speed", _w(0))                                   # 6 slices in 6 minutes
    for tau in (0.0, 1.0, 5.0):
        a = resilient_cost(twap, 600.0, _book(), tau)["impact_bps"][0]
        b = resilient_cost(fast, 600.0, _book(), tau)["impact_bps"][0]
        if tau == 0:
            assert np.isclose(a, 0.5) and np.isclose(b, 0.5)           # instant refill: same as round 1
        else:
            assert b > a > 0.5 - 1e-9                                  # less refill time -> dearer
    # back-to-back with no refill at all = one block of the same size
    huge = resilient_cost(fast, 600.0, _book(), 1e9)["impact_bps"][0]
    assert np.isclose(huge, walk_cost_bps(np.array([600.0]), np.zeros(1), FLAT)[0])


def test_round2_runner_on_fake_book(monkeypatch):
    """run_asset + prize + summarise end to end on a flat fake book."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("r2", Path(__file__).parents[1] / "pipeline" / "09b_money_reactions.py")
    r2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r2)
    days = 3
    secs = days * 86400 + 7200
    ph = pl.DataFrame({"time": pl.datetime_range(T0, T0 + timedelta(seconds=secs - 1), "1s", eager=True,
                                                 time_zone="UTC"),
                       "valid": True, "crossed": False, "mid": 100.0, "spread_bps": 0.2,
                       **{f"{s}_{k}": float(v) for s in ("bid", "ask") for k, v in zip((1, 2, 5, 10, 25), FLAT[0])}})
    monkeypatch.setattr(r2.ms1, "photos_at", lambda cfg, a, t, th: ph)
    cfg = SimpleNamespace(model=SimpleNamespace(seed=0), scheduled_windows=None)
    minutes = pl.DataFrame({"asset": "v.A", "time": pl.datetime_range(T0, T0 + timedelta(days=days), "1m",
                                                                     eager=True, time_zone="UTC")})
    ev_t = [T0 + timedelta(hours=h) for h in range(3, 70, 6)]
    events = pl.DataFrame({"asset": ["v.A"] * len(ev_t), "start": ev_t}).with_columns(
        pl.col("start").dt.cast_time_unit("us"))
    pol = {"Perfect foresight": foresight(minutes.with_columns(pl.col("time").dt.cast_time_unit("us")), events, 30),
           "_sizes": {"v.A": 400.0}, "_events": {"v.A": events["start"].dt.epoch("us").to_list()}}
    rows, fits, n = r2.run_asset(cfg, "v.A", pol, list(r2.REACTIONS), (50,), [(1, T0, T0 + timedelta(days=days))],
                                 15, 1, 30)
    tw0 = rows.filter((pl.col("policy") == "TWAP") & (pl.col("tau_min") == 0))
    assert n > 200 and fits[0]["used"] == tw0.height > 0.9 * n
    tw = rows.filter((pl.col("policy") == "TWAP") & (pl.col("tau_min") == 0))["impact_bps"]
    assert np.allclose(tw.to_numpy(), walk_cost_bps(np.array([200 / 6]), np.array([0.1]), FLAT)[0])   # 50% of 400
    # flat book, no real thinning: dumping must cost more than TWAP; speed costs more once refill is slow
    s = r2.ms1.summarise(rows.filter(pl.col("tau_min") == 1.0).drop("tau_min"), [], 20, 0)
    met = s.filter((pl.col("group") == "all series") & (pl.col("subset") == "all") & (pl.col("side") == "all")
                   & (pl.col("orders") == "met an event"))
    d = dict(zip(met["policy"], met["save_bps"]))
    assert d["Perfect foresight · dump"] < 0 and d["Perfect foresight · speed"] < 0
    assert d["Perfect foresight · dump"] < d["Perfect foresight · speed"]
    pz = r2.prize(rows, 20, 0)
    assert set(pz["orders"]) == {"met an event", "no event"}
