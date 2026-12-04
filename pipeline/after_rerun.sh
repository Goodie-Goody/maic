#!/usr/bin/env bash
# Wait for rerun_frozen.sh to end, then start the money simulation ONLY if the rerun
# finished cleanly (otherwise the sim would read stale model scores). Alerts via ntfy.
# Usage: setsid nohup bash pipeline/after_rerun.sh > logs/after_rerun.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
while pgrep -f rerun_frozen.sh > /dev/null; do sleep 60; done
if grep -q "^=== all done" logs/rerun.log && ! grep -q "^!!! step failed" logs/rerun.log; then
  echo "[ok] rerun clean, starting money simulation $(date)"
  git pull --rebase --autostash
  python pipeline/09_money_sim.py --config configs/v2_base.yaml > logs/money_sim.log 2>&1 &
  SIM=$!
  python pipeline/watch_log.py --log logs/money_sim.log --pid $SIM --name money_sim
  wait $SIM
  git add docs/results/money_sim && git commit -m "money simulation results" && \
    git pull --rebase --autostash && GIT_TERMINAL_PROMPT=0 git push
  echo "=== all done $(date)"
else
  echo "[stop] rerun did not finish cleanly; money simulation NOT started:"
  grep "^!!! step failed" logs/rerun.log
  python - <<'PY'
import os, sys
sys.path.insert(0, "src")
for ln in open(".env"):
    if "=" in ln and not ln.lstrip().startswith("#"):
        k, v = ln.strip().split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
from maic import watchdog as wd
wd.send_ntfy(os.environ["ALERT_NTFY_TOPIC"], "MAIC: money sim NOT started",
             "rerun_frozen.sh had a failed step; see logs/rerun.log", os.environ.get("ALERT_EMAIL_TO"), "stalled")
PY
fi
