"""B1: time is measured from timestamps, never from row counts."""

from datetime import datetime, timezone

import polars as pl
import pytest

from maic.timegrid import (assert_regular_grid, episodes, minutes_to_bars,
                           parse_window_months, seconds_to_bars)
from tests.conftest import grid


def test_parse_window_months_crosses_year():
    assert parse_window_months("2020-11", "2021-02") == [(2020, 11), (2020, 12), (2021, 1), (2021, 2)]
    with pytest.raises(ValueError):
        parse_window_months("2021-02", "2020-11")


def test_conversions_depend_on_bar_size():
    # v1: PURGE_ROWS = 30 was meant to be 30 minutes but was 5 minutes on a 10 s grid.
    assert minutes_to_bars(30, 10) == 180
    assert minutes_to_bars(30, 300) == 6
    assert seconds_to_bars(300, 10) == 30


def test_episode_duration_comes_from_timestamps():
    # 30 consecutive flagged 10 s bars = 300 seconds = 5 minutes.
    df = grid("BTC", 40, flag=[False] * 5 + [True] * 30 + [False] * 5)
    ep = episodes(df, "flag", bar_seconds=10)
    assert ep.height == 1
    assert ep["duration_s"][0] == 300
    # v1 computed duration_bars * 5 minutes = 150 minutes for the same run (30x too long).
    assert ep["n_bars"][0] * 5 * 60 == 9000


def test_episode_breaks_at_time_gaps():
    a = grid("BTC", 10, flag=[True] * 10)
    b = grid("BTC", 10, start=datetime(2024, 1, 1, 5, tzinfo=timezone.utc), flag=[True] * 10)
    ep = episodes(pl.concat([a, b]), "flag", bar_seconds=10)
    assert ep.height == 2


def test_assert_regular_grid_catches_wrong_bar_size():
    df = grid("BTC", 20, bar_seconds=10)
    assert_regular_grid(df, 10)
    with pytest.raises(AssertionError):
        assert_regular_grid(df, 300)
