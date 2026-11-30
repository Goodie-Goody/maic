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


def pid_alive(pid: int | None) -> bool:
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
        return "01_download" in cmd
    except OSError:
        return True


def other_downloader_running() -> bool:
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "01_download.py" in cmd and "watchdog" not in cmd:
            return True
    return False


def decide(status: dict | None, alive: bool, state: dict, t: datetime,
           stall_minutes: int = 20, digest_hours: float = 3, max_restarts: int = 3) -> dict:
    """Pure decision: what is happening and what to do. Returns
    {"health", "email": bool, "subject", "restart": bool}."""
    if status is None:
        return {"health": "no-status", "email": False, "restart": False, "subject": ""}
    updated = datetime.fromisoformat(status["updated"])
    age_min = (t - updated).total_seconds() / 60
    recent = [r for r in state.get("restarts", []) if t - datetime.fromisoformat(r) < timedelta(hours=6)]

    if status.get("finished"):
        done_key = status["started"]
        if state.get("finished_notified") == done_key:
            return {"health": "finished", "email": False, "restart": False, "subject": ""}
        return {"health": "finished", "email": True, "restart": False,
                "subject": "MAIC download FINISHED", "mark_finished": done_key}
    if alive:
        if age_min > stall_minutes:
            return {"health": "stalled", "email": True, "restart": False,
                    "subject": f"MAIC download STALLED (no progress for {age_min:.0f} min)"}
        last = state.get("last_digest")
        due = last is None or t - datetime.fromisoformat(last) >= timedelta(hours=digest_hours)
        return {"health": "running", "email": due, "restart": False, "digest": due,
                "subject": f"MAIC download running: {status['done']:,}/{status['total']:,}"}
    if len(recent) >= max_restarts:
        return {"health": "died", "email": not state.get("gave_up_notified"), "restart": False,
                "gave_up": True, "subject": f"MAIC download DIED {len(recent)} times in 6 h — NOT restarting"}
    return {"health": "died", "email": True, "restart": True,
            "subject": "MAIC download DIED — restarting automatically"}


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


def body(status: dict | None, verdict: dict, log_tail: str) -> str:
    s = status or {}
    parts = [f"Health: {verdict['health'].upper()}", ""]
    if s:
        pct = 100 * s.get("done", 0) / max(s.get("total", 1), 1)
        parts += [
            f"Progress: {s.get('done', 0):,} / {s.get('total', 0):,} files ({pct:.1f}%)",
            f"  ok {s.get('ok', 0):,} | already stored {s.get('already_stored', 0):,} | "
            f"missing {s.get('missing', 0):,} | errors {s.get('error', 0):,}",
            f"Speed: {s.get('files_per_s')} files/s, about {s.get('eta_h')} h left",
            f"Download process memory: {s.get('rss_mb')} MB",
            f"Started {s.get('started')}, last update {s.get('updated')} (UTC)",
        ]
        if s.get("recent_errors"):
            parts += ["", "Recent errors:"] + [f"  - {e}" for e in s["recent_errors"]]
    parts += ["", machine_report()]
    if verdict.get("restart"):
        parts += ["", "Restarted with the same command; finished files are skipped."]
    if verdict.get("gave_up"):
        parts += ["", "Too many deaths — log in and look: tail -100 ~/maic/logs/download.log"]
    parts += ["", "Last log lines:", log_tail]
    return "\n".join(parts)


def send_ntfy(topic: str, subject: str, text: str, email: str | None) -> None:
    """Send via ntfy.sh over plain HTTPS: a phone push (ntfy app, subscribe to
    the topic) and, if `email` is given, an email copy forwarded by ntfy."""
    import requests
    headers = {"Title": subject}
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
            raise RuntimeError(f"phone push sent, but ntfy refused the email copy: {why}")
        r = r2
    if r.status_code >= 400:
        raise RuntimeError(f"ntfy refused ({r.status_code}): {r.text.strip()[:300]}")


def send_email(subject: str, text: str) -> None:
    topic = os.environ.get("ALERT_NTFY_TOPIC")
    if topic:
        send_ntfy(topic, subject, text, os.environ.get("ALERT_EMAIL_TO"))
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
