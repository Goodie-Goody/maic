#!/usr/bin/env bash
# OPEN THE OKX LOCK BOX, ONCE. Design fixed beforehand: docs/results/LOCKBOX_DESIGN.md.
# Refuses to run if the box was already opened (results/LOCKBOX_OPENED exists) or if the code has
# uncommitted changes (so the exact code that opened it is on record).
# Usage: setsid nohup bash pipeline/11_lockbox.sh > logs/lockbox.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
MARK=results/LOCKBOX_OPENED
if [ -e "$MARK" ]; then
  echo "[refuse] the lock box was already opened:"; cat "$MARK"; exit 1
fi
if [ -n "$(git status --porcelain -- src pipeline configs/lockbox)" ]; then
  echo "[refuse] uncommitted code changes; commit or stash them first:"; git status --short -- src pipeline configs/lockbox
  exit 1
fi
COMMIT=$(git rev-parse --short HEAD)
mkdir -p results docs/results/lockbox
printf "opened %s UTC with commit %s\n" "$(date -u '+%Y-%m-%d %H:%M')" "$COMMIT" | tee "$MARK" \
  > docs/results/lockbox/OPENED.md
step() { echo "=== $*"; "$@" || echo "!!! step failed: $*"; }

for kind in transfer pooled transfer_bid_side; do
  for r in baselines xgboost_both_rel logreg_both_rel; do
    step python pipeline/04_train.py --config configs/lockbox/${kind}_$r.yaml
    step python pipeline/04b_summarise.py --name lb_${kind}_$r --out docs/results/lockbox/${kind}/$r
  done
  step python pipeline/05_report.py --config configs/lockbox/${kind}_baselines.yaml \
       --baselines lb_${kind}_baselines --models lb_${kind}_xgboost_both_rel lb_${kind}_logreg_both_rel \
       --out docs/results/lockbox/${kind}/report
done
echo "=== all done $(date)"
git add docs/results/lockbox && git commit -m "OKX lock box opened (commit $COMMIT): results" && \
  git pull --rebase --autostash && GIT_TERMINAL_PROMPT=0 git push
