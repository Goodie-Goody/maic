#!/usr/bin/env bash
# FRESH DAYS, Part A, ONCE. Design fixed beforehand: docs/results/FRESH_DAYS_DESIGN.md (11 Dec 2026).
# Refuses to run if already run (results/FRESH_DAYS_RUN exists) or if the code has uncommitted
# changes, so the exact code is on record. Run AFTER 01_download for 1-13 Dec has finished.
# Usage: setsid nohup bash pipeline/18_fresh_days.sh > logs/fresh_days.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
MARK=results/FRESH_DAYS_RUN
OUT=docs/results/fresh_days
RAW=${RAW_ROOT:-gs://maic-v2-data/maic_v2}
if [ -e "$MARK" ]; then
  echo "[refuse] fresh days were already run:"; cat "$MARK"; exit 1
fi
if [ -n "$(git status --porcelain -- src pipeline configs)" ]; then
  echo "[refuse] uncommitted code changes; commit or stash them first:"; git status --short -- src pipeline configs
  exit 1
fi
COMMIT=$(git rev-parse --short HEAD)
mkdir -p results "$OUT"
printf "run %s UTC with commit %s\n" "$(date -u '+%Y-%m-%d %H:%M')" "$COMMIT" | tee "$MARK" > "$OUT/RUN.md"
step() { echo "=== $*"; "$@" || echo "!!! step failed: $*"; }

# 1. December features (continue each series' November book), quality, labels
step python pipeline/02_build_features.py --config configs/v2_base.yaml --raw-root "$RAW" \
     --start 2026-12-01 --end 2026-12-13 --workers 9
step python pipeline/02b_quality_summary.py --out "$OUT/quality"
step python pipeline/03_make_labels.py --config configs/v2_base.yaml --usable "$OUT/quality/usable.csv" \
     --report-dir "$OUT/labels"
# 2. A1 (development venues) and A2 (OKX, lock-box transfer recipe)
for kind in dev okx; do
  for r in baselines xgboost_both_rel logreg_both_rel; do
    step python pipeline/04_train.py --config configs/fresh/${kind}_$r.yaml
    step python pipeline/04b_summarise.py --name fresh_${kind}_$r --out $OUT/$kind/$r
  done
  step python pipeline/05_report.py --config configs/fresh/${kind}_baselines.yaml \
       --baselines fresh_${kind}_baselines --models fresh_${kind}_xgboost_both_rel fresh_${kind}_logreg_both_rel \
       --out $OUT/$kind/report
done
# 3. Claim 6: the 17:44 New York cluster
step python pipeline/18b_fresh_clock.py --config configs/v2_base.yaml --out $OUT/clock_1744.md
echo "=== all done $(date)"
git add "$OUT" && git commit -m "Fresh days run (commit $COMMIT): results" && \
  git pull --rebase --autostash && GIT_TERMINAL_PROMPT=0 git push
