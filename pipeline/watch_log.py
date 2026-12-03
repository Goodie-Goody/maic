"""Phone alerts (ntfy) for any long job that writes a log: follows the log and
a process id, and pushes when

  * a new stage starts or finishes  (lines starting with '===' or '[ok] written')
  * something goes wrong            (Traceback / Error / '! ... failed' / Killed)
  * the log is silent for --stall-minutes while the process is alive (once)
  * the process ends                (with the last log lines)

Uses ALERT_NTFY_TOPIC (and ALERT_EMAIL_TO) from .env, like pipeline/watchdog.py.

Example (model runs, pid from the "[1] 25713" line):
    nohup .venv/bin/python pipeline/watch_log.py --log logs/models.log --pid 25713 --name models > logs/watch_models.log 2>&1 &
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from maic import watchdog as wd  # noqa: E402

STAGE = re.compile(r"^(===|\[ok\] written|fold \d+ )")
BAD = re.compile(r"Traceback|Error|! .* failed|Killed|MemoryError")


def load_dotenv():
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--name", default="job")
    ap.add_argument("--stall-minutes", type=float, default=90)
    ap.add_argument("--every", type=float, default=30, help="seconds between checks")
    ap.add_argument("--folds", action="store_true", help="also push every 'fold N' line")
    args = ap.parse_args()
    load_dotenv()
    topic, email = os.environ.get("ALERT_NTFY_TOPIC"), os.environ.get("ALERT_EMAIL_TO")
    if not topic:
        sys.exit("ALERT_NTFY_TOPIC missing in .env")

    def push(title, text, health):
        try:
            wd.send_ntfy(topic, f"MAIC {args.name}: {title}", text or "-", email if health != "running" else None, health)
            print(f"[push] {title}", flush=True)
        except Exception as e:                      # noqa: BLE001
            print(f"[push failed] {e}", flush=True)

    log = Path(args.log)
    pos, last_change, stalled, recent = 0, time.time(), False, []
    push("watching", f"following {log.name}, pid {args.pid}", "running")
    while True:
        lines = []
        if log.exists():
            with log.open(errors="ignore") as fh:
                fh.seek(pos)
                chunk = fh.read()
                pos = fh.tell()
            lines = [ln for ln in chunk.splitlines() if ln.strip()]
        if lines:
            last_change, stalled = time.time(), False
            recent = (recent + lines)[-15:]
        stage = [ln for ln in lines if STAGE.search(ln) and (args.folds or not ln.startswith("fold "))]
        bad = [ln for ln in lines if BAD.search(ln)]
        if stage:
            push(stage[-1][:80], "\n".join(stage[-8:]), "running")
        if bad:
            push("problem", "\n".join(recent), "stalled")
        if not alive(args.pid):
            time.sleep(5)
            push("finished", "\n".join(recent[-12:]) or "(log empty)", "finished")
            return
        if not stalled and time.time() - last_change > args.stall_minutes * 60:
            stalled = True
            push(f"no log output for {args.stall_minutes:.0f} min", "\n".join(recent[-8:]), "stalled")
        time.sleep(args.every)


if __name__ == "__main__":
    main()
