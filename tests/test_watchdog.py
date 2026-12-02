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
    hb = {**status(minutes_ago=45), "heartbeat": True}
    v = wd.decide(hb, True, {}, T)
    assert v["health"] == "stalled" and v["email"]
    assert not wd.decide(hb, True, {"stall_notified": hb["updated"]}, T)["email"]       # only once
    assert wd.decide(status(minutes_ago=45), True, {}, T)["health"] == "running"        # no heartbeat: wait longer
    assert wd.decide(status(minutes_ago=200), True, {}, T)["health"] == "stalled"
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


def test_phone_message_is_short_and_has_per_coin_lines():
    s = {**status(), "ok": 40, "exists": 10, "missing": 2, "error": 0, "files_per_s": 12.0, "eta_h": 1.5,
         "rss_mb": 1024, "series": {"binance BTCUSDT trades": {"expected": 10, "ok": 10, "missing": 0, "error": 0},
                                    "binance BTCUSDT orderbook": {"expected": 10, "ok": 4, "missing": 1, "error": 0}}}
    text = wd.body(s, {"health": "running"}, "2026-11-30 14:23:17,837 INFO binance BTCUSDT trades ok")
    assert "50%" in text and "binance BTC: trades 100% · book 40% (1 missing)" in text
    assert "Last log lines" not in text                      # digests skip the log
    died = wd.body(s, {"health": "died", "restart": True}, "2026-11-30 14:23:17,837 WARNING   pool  full")
    assert "14:23 WARNING pool full" in died and "Restarted" in died


def test_ntfy_title_is_latin1_safe(monkeypatch):
    sent = {}

    class R:
        status_code, text = 200, ""

    def fake_post(url, data, headers, timeout):
        sent.update(headers)
        headers["Title"].encode("latin-1")                  # would raise before the fix
        return R()

    import requests
    monkeypatch.setattr(requests, "post", fake_post)
    wd.send_ntfy("t", "MAIC features DIED — restarting → now", "body ✅", None, "died")
    assert sent["Title"] == "MAIC features DIED - restarting -> now" and sent["Priority"] == "urgent"
