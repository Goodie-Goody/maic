"""Watchdog decisions (pure logic, no email, no processes)."""
from datetime import datetime, timedelta, timezone

from maic import watchdog as wd

T = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)


def status(minutes_ago=1, finished=False):
    return {"pid": 1, "argv": ["x"], "started": "2026-11-30T02:00:00+00:00", "done": 50, "total": 100,
            "updated": (T - timedelta(minutes=minutes_ago)).isoformat(), "finished": finished}


def test_running_sends_digest_only_when_due():
    v = wd.decide(status(), True, {}, T)
    assert v["health"] == "running" and v["email"] and v["digest"]
    v = wd.decide(status(), True, {"last_digest": (T - timedelta(hours=1)).isoformat()}, T)
    assert not v["email"]


def test_stalled_and_died_and_restart_limit():
    assert wd.decide(status(minutes_ago=45), True, {}, T)["health"] == "stalled"
    v = wd.decide(status(minutes_ago=45), False, {}, T)
    assert v["health"] == "died" and v["restart"] and v["email"]
    three = {"restarts": [(T - timedelta(hours=h)).isoformat() for h in (1, 2, 3)]}
    v = wd.decide(status(), False, three, T)
    assert not v["restart"] and v["gave_up"] and v["email"]
    assert not wd.decide(status(), False, {**three, "gave_up_notified": True}, T)["email"]
    old = {"restarts": [(T - timedelta(hours=h)).isoformat() for h in (7, 8, 9)]}
    assert wd.decide(status(), False, old, T)["restart"]     # old restarts do not count


def test_finished_emails_once():
    v = wd.decide(status(finished=True), False, {}, T)
    assert v["email"] and v["mark_finished"]
    assert not wd.decide(status(finished=True), False, {"finished_notified": v["mark_finished"]}, T)["email"]
