"""Check on the download every 10 minutes; email + auto-restart (see src/maic/watchdog.py).

One-off email test (after putting ALERT_SMTP_* in .env):
    .venv/bin/python pipeline/watchdog.py --test-email

Install (runs every 10 minutes, survives logouts and reboots of tmux):
    (crontab -l 2>/dev/null; echo "*/10 * * * * cd $HOME/maic && .venv/bin/python pipeline/watchdog.py >> logs/watchdog.log 2>&1") | crontab -
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from maic import watchdog as wd  # noqa: E402


def load_dotenv():
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="ignore").splitlines()[-n:])
    except OSError:
        return "(no log yet)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status-file", default=str(REPO / "logs" / "download_status.json"))
    ap.add_argument("--state-file", default=str(REPO / "logs" / "watchdog_state.json"))
    ap.add_argument("--log-file", default=str(REPO / "logs" / "download.log"))
    ap.add_argument("--digest-hours", type=float, default=3)
    ap.add_argument("--stall-minutes", type=int, default=20)
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--test-email", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    if args.test_email:
        wd.send_email("MAIC watchdog test", "If you can read this, alerts work.\n\n" + wd.machine_report())
        print("test email sent")
        return

    status_path, state_path = Path(args.status_file), Path(args.state_file)
    status = json.loads(status_path.read_text()) if status_path.exists() else None
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    t = wd.now()
    alive = wd.pid_alive(status.get("pid")) if status else False
    if status and not alive and wd.other_downloader_running():
        alive = True  # started by hand; its first status update is on the way

    v = wd.decide(status, alive, state, t, args.stall_minutes, args.digest_hours)
    print(f"{t.isoformat(timespec='seconds')} health={v['health']}"
          + (f" done={status['done']}/{status['total']}" if status else ""))

    if v.get("restart") and not args.no_restart:
        pid = wd.restart(status, REPO / "logs" / "download.stderr")
        state.setdefault("restarts", []).append(t.isoformat())
        print(f"restarted, new pid {pid}")
    if v["email"]:
        try:
            wd.send_email(v["subject"], wd.body(status, v, tail(Path(args.log_file))), v["health"])
            if v.get("digest"):
                state["last_digest"] = t.isoformat()
            if v.get("mark_finished"):
                state["finished_notified"] = v["mark_finished"]
            if v.get("gave_up"):
                state["gave_up_notified"] = True
        except Exception as e:  # never let email trouble stop the checks
            print(f"email failed: {e}")
    if v["health"] == "running":
        state.pop("gave_up_notified", None)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
