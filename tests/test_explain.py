from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from maic.explain import anchor_test, event_windows, lead_side, ny_clock, regular_grid

T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)


def test_event_windows_and_lead_side():
    n = 200
    g = pl.DataFrame({"time": [T0 + timedelta(minutes=i) for i in range(n)],
                      "bid_rel": np.ones(n), "ask_rel": np.ones(n), "x": np.arange(n, dtype=float)})
    g = g.with_columns(pl.when(pl.col("x").is_between(100, 101)).then(0.3).otherwise(pl.col("bid_rel")).alias("bid_rel"),
                       pl.when(pl.col("x") == 150).then(0.2).otherwise(pl.col("ask_rel")).alias("ask_rel"))
    starts = pl.Series([T0 + timedelta(minutes=100), T0 + timedelta(minutes=150), T0 + timedelta(minutes=5)])
    w = event_windows(regular_grid(g), starts, ["x", "bid_rel", "ask_rel"], before=10, after=5)
    e0 = w.filter(pl.col("event") == 0)
    assert e0["x"].to_list() == list(range(90, 106))                    # start + k, k = -10..5
    assert w.filter(pl.col("event") == 2)["x"].is_nan().sum() == 5        # before the data starts
    assert lead_side(w)["lead"].to_list() == ["bid", "ask", None]          # third: tie (both 1)


def test_ny_clock_and_dst():
    winter = pl.Series([datetime(2026, 1, 6, 22, 44, tzinfo=timezone.utc)])
    summer = pl.Series([datetime(2026, 7, 6, 21, 44, tzinfo=timezone.utc)])
    for s in (winter, summer):
        c = ny_clock(s).row(0, named=True)
        assert c["ny_min"] == 17 * 60 + 44
    assert ny_clock(winter)["regime"][0].startswith("EST") and ny_clock(summer)["regime"][0].startswith("EDT")


def _clock_frames(utc_anchored: bool):
    """Events every day at 22:44 UTC (UTC-anchored) or 17:44 NY (NY-anchored), winter + summer."""
    days = [datetime(2026, 1, 5, tzinfo=timezone.utc) + timedelta(days=d) for d in range(30)] + \
           [datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(days=d) for d in range(30)]
    starts = []
    for d in days:
        summer = d.month == 6
        starts.append(d + timedelta(hours=22, minutes=44) if utc_anchored or not summer
                      else d + timedelta(hours=21, minutes=44))
    known = pl.Series([d + timedelta(minutes=m) for d in days for m in range(1440)])
    return ny_clock(pl.Series(starts)), ny_clock(known)


def test_anchor_test_tells_ny_from_utc():
    s, k = _clock_frames(utc_anchored=False)
    a = anchor_test(s, k, 17 * 60 + 44)
    same = a.filter(pl.col("reading") == "same NY time")
    assert (same["x_all_day"] > 50).all()                                 # high in both regimes
    s, k = _clock_frames(utc_anchored=True)
    a = anchor_test(s, k, 17 * 60 + 44)
    summer = a.filter(pl.col("regime").str.starts_with("EDT"))
    assert summer.filter(pl.col("reading") == "same NY time")["x_all_day"][0] == 0
    assert summer.filter(pl.col("reading").str.starts_with("NY +1h"))["x_all_day"][0] > 50
