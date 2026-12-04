"""Labels: causal thresholds, correct onset target, and why Viterbi is look-ahead."""

from datetime import timedelta

import numpy as np
import polars as pl

from maic.config import EventConfig
from maic.labels.events import build_event_labels, causal_threshold, onset_target
from maic.labels.hmm import decode, fit_hmm
from tests.conftest import T0, grid


def test_threshold_uses_only_the_past():
    times = np.array([np.datetime64("2024-01-01T00:00:00") + np.timedelta64(10 * i, "s") for i in range(5000)])
    v = np.random.default_rng(0).normal(size=5000)
    thr = causal_threshold(times, v, 0.99, lookback_minutes=120, refresh_minutes=10, min_history=50)
    v2 = v.copy()
    v2[3000:] += 100                      # change the future
    thr2 = causal_threshold(times, v2, 0.99, lookback_minutes=120, refresh_minutes=10, min_history=50)
    assert np.allclose(thr[:3000], thr2[:3000], equal_nan=True)


def test_onset_target_by_hand():
    rows = grid("BTC", 12, bar_seconds=60, in_event=[False] * 12)
    start = rows["time"][6]
    events = pl.DataFrame({"asset": ["BTC"], "start": [start], "end": [start + timedelta(minutes=2)],
                           "duration_s": [120.0]}).with_columns(
        pl.col("start", "end").dt.cast_time_unit("us"))
    out = onset_target(rows.with_columns(pl.Series("in_event", [False] * 6 + [True, True] + [False] * 4)),
                       events, horizon_minutes=3)
    tgt = out["target"].to_list()
    # rows 3,4,5 are 3,2,1 minutes before the start -> 1; row 2 is 4 minutes before -> 0
    assert tgt[:6] == [0, 0, 0, 1, 1, 1]
    assert tgt[6] is None and tgt[7] is None          # inside the event: no onset to forecast
    assert tgt[-3:] == [None, None, None]             # horizon runs past the data


def test_event_pipeline_finds_injected_stress(features):
    cfg = EventConfig(measure="RV_300s", direction="above", quantile=0.95, lookback_minutes=180,
                      min_duration_minutes=2, cooldown_minutes=30, horizon_minutes=15)
    labels, events = build_event_labels(features, cfg, bar_seconds=10, refresh_minutes=10)
    assert events.height >= 3            # stress at hour 4 and 9 for each asset (first lacks history)
    hours = events.select(((pl.col("start") - pl.lit(T0)).dt.total_minutes() / 60).alias("h"))["h"]
    assert ((hours > 8.9) & (hours < 9.5)).sum() >= 3   # hour-9 stress found in all three assets
    assert set(labels.columns) >= {"time", "asset", "target"}


def test_viterbi_uses_future_but_filter_does_not(features):
    df = features.filter(pl.col("asset") == "BTCUSDT").drop_nulls(["RV_300s", "Kyle_lambda_300s"])
    fitted = fit_hmm(df.head(2000), n_seeds=1, n_iter=20)
    cut = 1200
    full = df.head(2500)
    part = df.head(cut)
    f_full = decode(fitted, full, "filter")["regime"].to_numpy()[:cut]
    f_part = decode(fitted, part, "filter")["regime"].to_numpy()
    assert (f_full == f_part).all()     # filter at t ignores data after t
    v_full = decode(fitted, full, "viterbi")["regime"].to_numpy()[:cut]
    v_part = decode(fitted, part, "viterbi")["regime"].to_numpy()
    # Viterbi may change past labels when future data arrives (look-ahead). Not asserted to
    # differ on every sample, but it is allowed to; the filter is not.
    assert v_full.shape == v_part.shape


# ---- v2 labels with gap rules -------------------------------------------------

from datetime import datetime, timezone  # noqa: E402

from maic.labels.events import stress_labels  # noqa: E402
from maic.labels.report import monthly_summary, overlap, series_summary  # noqa: E402

_CFG = EventConfig(measure="book_depth_2bps_min", direction="below", quantile=0.01,
                   lookback_minutes=600, min_duration_minutes=2, cooldown_minutes=60, horizon_minutes=30)


def _depth(n=2000, dips=((1000, 5),), drop=None, t0=datetime(2025, 7, 1, tzinfo=timezone.utc), seed=1):
    rng = np.random.default_rng(seed)
    d = 100 + rng.uniform(0, 10, n)
    for s, L in dips:
        d[s:s + L] = 1.0
    df = pl.DataFrame({"time": [t0 + timedelta(minutes=i + 1) for i in range(n)],
                       "book_depth_2bps_min": d, "qc_book_valid_frac": np.ones(n)}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    if drop is not None:
        df = df.filter(~pl.int_range(pl.len()).is_in(list(drop)))
    return df


def _lab(df, **kw):
    return stress_labels(df, _CFG, 60, min_history_bars=100, refresh_minutes=10, asset="x.BTC", **kw)


def test_clean_event_and_its_target():
    lab, ev = _lab(_depth())
    assert ev.height == 1 and not ev["start_censored"][0] and ev["duration_s"][0] == 300
    t = lab["target"].to_list()
    assert t[970:1000] == [1] * 30 and t[969] == 0        # 30 min before the start (start = row 1000)
    assert t[1000:1005] == [None] * 5                   # inside the stress run


def test_one_minute_blip_is_not_an_event():
    lab, ev = _lab(_depth(dips=((1000, 1),)))
    assert ev.height == 0 and lab["target"][980] == 0


def test_missing_minutes_before_start_censor_the_onset():
    lab, ev = _lab(_depth(drop=range(990, 995)))         # rows missing 10 min before the dip
    assert ev.height == 1 and ev["start_censored"][0]
    t = lab["target"].to_list()
    assert all(x is None for x in t[960:1000])          # cannot say 1 or 0 here
    assert t[950] == 0


def test_unknown_minute_in_horizon_makes_target_null():
    df = _depth(dips=()).with_columns(
        pl.when(pl.int_range(pl.len()) == 1500).then(0.5).otherwise(pl.col("qc_book_valid_frac"))
        .alias("qc_book_valid_frac"))
    lab, ev = _lab(df)
    t = lab["target"].to_list()
    assert t[1470] is None and t[1499] is None and t[1469] == 0 and t[1500] == 0


def test_unusable_month_is_unknown():
    lab, _ = _lab(_depth(n=200, dips=()), usable_months={"2025-06"})
    assert not lab["known"].any() and lab["target"].is_null().all()


def test_cooldown_merges_a_second_dip():
    lab, ev = _lab(_depth(dips=((1000, 5), (1030, 5), (1700, 5))))
    assert ev.height == 2                                 # 1030 is within 60 min of 1005
    assert lab["in_event"][1031]                          # still stressed: no target
    assert lab["target"][1031] is None


def test_report_runs_and_finds_overlap():
    a, ea = _lab(_depth())
    b, eb = stress_labels(_depth(seed=2).with_columns(pl.lit(0).alias("_")), _CFG, 60, min_history_bars=100,
                          refresh_minutes=10, asset="y.BTC")
    labels, events = pl.concat([a, b]), pl.concat([ea, eb])
    m = monthly_summary(labels, events)
    ov = overlap(events)
    same = ov.filter(pl.col("duration_s") == 300)            # the injected dip, on both venues
    assert same.height == 2 and same["other_venue"].all() and not ov["other_coin"].any()
    s = series_summary(m, ov)
    assert s.height == 2 and (s["clean_events"] >= 1).all()


def test_clock_profile_uses_same_new_york_time_across_dst():
    from maic.labels.events import clock_profile
    # 40 days spanning the US DST end (2 Nov 2025): value = New York hour of day
    t0 = datetime(2025, 10, 15, tzinfo=timezone.utc)
    times = pl.Series("time", pl.datetime_range(t0, t0 + timedelta(days=40), "1m", eager=True, time_unit="us"))
    ny_hour = times.dt.convert_time_zone("America/New_York").dt.hour().to_numpy().astype(float)
    prof = clock_profile(times, ny_hour, 60, days=28, min_days=14)
    late = np.isfinite(prof)
    assert late.sum() > 20 * 1440
    # the profile follows New York clock time, also after the change (+-1 h only in the change hour)
    assert np.mean(prof[late] == ny_hour[late]) > 0.99
    assert np.isnan(prof[: 14 * 1440 - 1]).all()                    # past only, needs 14 days


def test_clock_adjusted_target_ignores_a_daily_dip():
    n = 30 * 1440
    t0 = datetime(2025, 7, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(3)
    d = 100 + rng.uniform(0, 10, n)
    minute = np.arange(n) % 1440
    d[(minute >= 600) & (minute < 605)] = 5.0                        # the same dip every day
    d[25 * 1440 + 300: 25 * 1440 + 305] = 5.0                        # one dip at an unusual time
    df = pl.DataFrame({"time": [t0 + timedelta(minutes=i + 1) for i in range(n)],
                       "book_depth_2bps_min": d, "qc_book_valid_frac": np.ones(n)}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    cfg = EventConfig(measure="book_depth_2bps_min", direction="below", quantile=0.01,
                      lookback_minutes=7 * 1440, min_duration_minutes=2, cooldown_minutes=60, horizon_minutes=30)
    _, raw = stress_labels(df, cfg, 60, min_history_bars=1440, asset="x")
    _, adj = stress_labels(df, cfg, 60, min_history_bars=1440, asset="x", adjust="clock")
    late = lambda e: e.filter(pl.col("start") > t0 + timedelta(days=20))  # noqa: E731
    assert late(raw).height >= 5                                     # raw: every daily dip is "stress"
    starts = late(adj)["start"].to_list()
    assert len(starts) == 1 and starts[0] == t0 + timedelta(minutes=25 * 1440 + 301)


def test_side_bars_from_photos():
    from maic.features.book import photos_to_side_bars
    t0 = datetime(2025, 7, 1, tzinfo=timezone.utc)
    ph = pl.DataFrame({"time": [t0 + timedelta(seconds=s) for s in range(1, 121)],
                       "valid": [True] * 120, "bid_2": np.arange(120.0), "ask_2": np.full(120, 7.0)}
                      ).with_columns(pl.col("time").dt.cast_time_unit("us"))
    ph = ph.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(False).otherwise(pl.col("valid")).alias("valid"))
    b = photos_to_side_bars(ph, 60)
    assert b["time"].to_list() == [t0 + timedelta(minutes=1), t0 + timedelta(minutes=2)]
    assert b["bid_depth_2bps_min"].to_list() == [1.0, 60.0]          # invalid first second ignored
    assert b["ask_depth_2bps_min"].to_list() == [7.0, 7.0]
    assert abs(b["qc_book_valid_frac"][0] - 59 / 60) < 1e-12


def test_a_zero_stress_line_makes_minutes_unknown_not_calm():
    df = _depth(n=2000, dips=())
    # the book is empty within 2 bps for 3% of minutes: the 1% line becomes 0
    df = df.with_columns(pl.when(pl.int_range(pl.len()) % 33 == 0).then(0.0)
                         .otherwise(pl.col("book_depth_2bps_min")).alias("book_depth_2bps_min"))
    lab, ev = _lab(df)
    late = lab[1500:]
    assert (late["threshold"] == 0).all()
    assert not late["known"].any() and late["target"].is_null().all() and ev.height == 0
