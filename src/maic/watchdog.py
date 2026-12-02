"""Watchdog for long downloads: checks health, restarts if dead, emails you.

Run every 10 minutes by cron (see pipeline/watchdog.py). It reads the status
file that pipeline/01_download.py writes every 100 files and decides:

  running   status updated recently and the process is alive -> quiet
            (a progress digest goes out every `digest_hours`)
  stalled   process alive but no update for `stall_minutes` -> email
  died      process gone and not finished -> email + restart (resumable),
            at most `max_restarts` times per 6 hours, then email and stop
  finished  -> one email with the final counts

Easiest (works from cloud VMs, no password): ntfy.sh over HTTPS, in .env
  ALERT_NTFY_TOPIC=maic-<random letters>      (keep it unguessable)
  ALERT_EMAIL_TO=you@gmail.com                (ntfy forwards a copy by email)
and optionally the ntfy phone app subscribed to that topic for push alerts.

Otherwise email goes over Gmail SMTP with an app password kept in .env:
  ALERT_SMTP_USER=you@gmail.com
  ALERT_SMTP_PASSWORD=xxxx xxxx xxxx xxxx      (Google account > App passwords)
  ALERT_EMAIL_TO=you@gmail.com                 (optional; defaults to the user)
"""

from __future__ import annotations

import json
import os
import shutil
import smtplib
import subprocess
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path


def now() -> datetime:
    return datetime.now(timezone.utc)


def script_of(status: dict | None) -> str:
    """Which pipeline script a status file belongs to, e.g. '01_download.py'."""
    argv = (status or {}).get("argv") or []
    return Path(argv[1]).name if len(argv) > 1 else "01_download.py"


def pid_alive(pid: int | None, script: str = "01_download") -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie or a reused pid running something else does not count
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        return Path(script).stem in cmd
    except OSError:
        return True


def other_downloader_running(script: str = "01_download.py") -> bool:
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if script in cmd and "watchdog" not in cmd and "status.py" not in cmd:
            return True
    return False


def decide(status: dict | None, alive: bool, state: dict, t: datetime,
           stall_minutes: int = 20, digest_hours: float = 3, max_restarts: int = 3) -> dict:
    """Pure decision: what is happening and what to do. Returns
    {"health", "email": bool, "subject", "restart": bool}."""
    if status is None:
        return {"health": "no-status", "email": False, "restart": False, "subject": ""}
    name = status.get("name", "download")
    updated = datetime.fromisoformat(status["updated"])
    age_min = (t - updated).total_seconds() / 60
    recent = [r for r in state.get("restarts", []) if t - datetime.fromisoformat(r) < timedelta(hours=6)]

    if status.get("finished"):
        done_key = status["started"]
        if state.get("finished_notified") == done_key:
            return {"health": "finished", "email": False, "restart": False, "subject": ""}
        return {"health": "finished", "email": True, "restart": False,
                "subject": f"MAIC {name} FINISHED", "mark_finished": done_key}
    if alive:
        # jobs that only report when a whole month finishes (no heartbeat) can be
        # silent for an hour or more while healthy: give them longer
        limit = stall_minutes if status.get("heartbeat") else max(stall_minutes, 180)
        if age_min > limit:
            already = state.get("stall_notified") == status["updated"]
            return {"health": "stalled", "email": not already, "restart": False, "mark_stall": status["updated"],
                    "subject": f"MAIC {name} STALLED (no progress for {age_min:.0f} min)"}
        last = state.get("last_digest")
        due = last is None or t - datetime.fromisoformat(last) >= timedelta(hours=digest_hours)
        return {"health": "running", "email": due, "restart": False, "digest": due,
                "subject": f"MAIC {name} {100 * status['done'] / max(status['total'], 1):.0f}% done"}
    if len(recent) >= max_restarts:
        return {"health": "died", "email": not state.get("gave_up_notified"), "restart": False,
                "gave_up": True, "subject": f"MAIC {name} DIED {len(recent)} times in 6 h - NOT restarting"}
    return {"health": "died", "email": True, "restart": True,
            "subject": f"MAIC {name} DIED - restarting automatically"}


def machine_report() -> str:
    lines = []
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        lines.append(f"VM memory: {mem['MemAvailable'] / 1048576:.1f} GB free of {mem['MemTotal'] / 1048576:.1f} GB")
    except Exception:
        pass
    du = shutil.disk_usage("/")
    lines.append(f"VM disk: {du.free / 1e9:.0f} GB free of {du.total / 1e9:.0f} GB")
    return "\n".join(lines)


TAGS = {"running": ("arrow_down", "default"), "finished": ("white_check_mark", "high"),
        "stalled": ("warning", "high"), "died": ("rotating_light", "urgent"), "no-status": ("grey_question", "default")}


def bar(frac: float, width: int = 12) -> str:
    full = max(0, min(width, round(frac * width)))
    return "▓" * full + "░" * (width - full)


def short_log(lines: str, n: int = 6) -> str:
    """Last n log lines, trimmed for a phone: drop the date and INFO, keep the message."""
    out = []
    for line in lines.splitlines()[-n:]:
        parts = line.split(" ", 3)            # date, time, LEVEL, message
        if len(parts) == 4 and parts[0][:2] == "20":
            level = "" if parts[2] == "INFO" else parts[2] + " "
            line = f"{parts[1][:5]} {level}{' '.join(parts[3].split())}"
        out.append(line[:110])
    return "\n".join(out)


def per_coin(series: dict) -> list[str]:
    """One short line per venue+coin: % done for each kind (trades / orderbook / months)."""
    rows: dict = {}
    for key, c in series.items():
        venue, sym, kind = key.split()
        have, exp = c.get("ok", 0) + c.get("exists", 0), c.get("expected", 0) or 1
        rows.setdefault((venue, sym), []).append((kind, 100 * have / exp, c.get("missing", 0), c.get("error", 0)))
    lines = []
    for (venue, sym) in sorted(rows):
        parts = rows[(venue, sym)]
        miss = sum(p[2] for p in parts); err = sum(p[3] for p in parts)
        extra = ([f"{miss} missing"] if miss else []) + ([f"{err} ERR"] if err else [])
        label = {"orderbook": "book"}
        lines.append(f"{venue} {sym.replace('USDT', '')}: "
                     + " · ".join(f"{label.get(k, k)} {pct:.0f}%" for k, pct, _, _ in sorted(parts, key=lambda p: p[0] != "trades"))
                     + (f" ({', '.join(extra)})" if extra else ""))
    return lines


def body(status: dict | None, verdict: dict, log_tail: str) -> str:
    s = status or {}
    parts = []
    if s:
        total = max(s.get("total", 1), 1)
        frac = s.get("done", 0) / total
        stored = s.get("ok", 0) + s.get("exists", 0)
        mem = (s.get("rss_mb") or 0) / 1024
        parts += [
            f"{bar(frac)} {100 * frac:.0f}%",
            f"{s.get('done', 0):,} / {total:,} {s.get('unit', 'files')} · stored {stored:,}",
            f"missing {s.get('missing', 0):,} · errors {s.get('error', 0):,}",
            f"{s.get('rate_text') or str(s.get('files_per_s')) + ' files/s'} · ~{s.get('eta_h')} h left · uses {mem:.1f} GB",
        ]
        if s.get("series"):
            parts += [""] + per_coin(s["series"])
        if s.get("recent_errors"):
            parts += ["", "Recent errors:"] + [f"• {e[:150]}" for e in s["recent_errors"][-3:]]
    parts += ["", machine_report().replace("VM ", "")]
    if verdict.get("restart"):
        parts += ["", "Restarted automatically; finished files are skipped."]
    if verdict.get("gave_up"):
        parts += ["", "Died too often, NOT restarting. Check: tail -100 ~/maic/logs/download.log"]
    if verdict["health"] != "running":
        parts += ["", "Last log lines:", short_log(log_tail)]
    return "\n".join(parts)


def send_ntfy(topic: str, subject: str, text: str, email: str | None, health: str | None = None) -> None:
    """Send via ntfy.sh over plain HTTPS: a phone push (ntfy app, subscribe to
    the topic) and, if `email` is given, an email copy forwarded by ntfy."""
    import requests
    # HTTP headers must be latin-1: swap dashes/arrows, drop anything else odd
    safe = subject.replace("—", "-").replace("–", "-").replace("→", "->")
    headers = {"Title": safe.encode("latin-1", "replace").decode("latin-1")}
    if health in TAGS:
        headers["Tags"], headers["Priority"] = TAGS[health]
    if email:
        headers["Email"] = email
    url = f"https://ntfy.sh/{topic}"
    body = text.encode("utf-8")[:3900]
    r = requests.post(url, data=body, headers=headers, timeout=30)
    if r.status_code >= 400 and email:
        # email forwarding refused: still send the phone push, and say why
        why = r.text.strip()[:300]
        headers.pop("Email")
        r2 = requests.post(url, data=body, headers=headers, timeout=30)
        if r2.status_code < 400:
            print(f"note: phone push sent, but ntfy refused the email copy: {why}")
            return
        r = r2
    if r.status_code >= 400:
        raise RuntimeError(f"ntfy refused ({r.status_code}): {r.text.strip()[:300]}")


def send_email(subject: str, text: str, health: str | None = None) -> None:
    topic = os.environ.get("ALERT_NTFY_TOPIC")
    if topic:
        send_ntfy(topic, subject, text, os.environ.get("ALERT_EMAIL_TO"), health)
        return
    user = os.environ.get("ALERT_SMTP_USER")
    pw = os.environ.get("ALERT_SMTP_PASSWORD")
    to = os.environ.get("ALERT_EMAIL_TO") or user
    if not (user and pw):
        raise RuntimeError("ALERT_SMTP_USER / ALERT_SMTP_PASSWORD not set in .env")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(text)
    pw = pw.replace(" ", "")
    errors = []
    for port in (465, 587):  # SSL first, then STARTTLS
        try:
            if port == 465:
                s = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30)
            else:
                s = smtplib.SMTP("smtp.gmail.com", 587, timeout=30)
                s.ehlo(); s.starttls(); s.ehlo()
            with s:
                s.login(user, pw)
                s.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError as e:
            raise RuntimeError(f"Gmail refused the login for {user}: check the app password "
                               f"(16 letters, made at myaccount.google.com/apppasswords). {e}") from e
        except Exception as e:
            errors.append(f"port {port}: {type(e).__name__}: {e}")
    raise RuntimeError("could not send email; " + " | ".join(errors))


def restart(status: dict, stderr_file: Path) -> int:
    """Start the same download again, detached (its log goes to logs/download.log
    by itself; crashes/tracebacks land in stderr_file)."""
    with open(stderr_file, "a") as err:
        p = subprocess.Popen(status["argv"], cwd=status.get("cwd"), stdout=subprocess.DEVNULL, stderr=err,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    return p.pid
