#!/usr/bin/env bash
# Part B (EXPLORATORY round 2): labels -> baselines -> frozen XGBoost and logistic (trade-only inputs)
# -> report -> Terra and FTX case studies -> push. Design: docs/results/PARTB_DESIGN.md + ITERATIONS.md.
# Usage: setsid nohup bash pipeline/15_partb_run.sh > logs/partb_run.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
step() { echo "=== $*"; "$@" || echo "!!! step failed: $*"; }
C=configs/partb
step python pipeline/14_partb_labels.py --config $C/base.yaml
for r in baselines xgboost logreg; do
  step python pipeline/04_train.py --config $C/$r.yaml
  step python pipeline/04b_summarise.py --name pb_$r --out docs/results/partb/$r
done
step python pipeline/05_report.py --config $C/baselines.yaml --baselines pb_baselines \
     --models pb_xgboost pb_logreg --out docs/results/partb/report
RUNS="XGBoost=pb_xgboost:model,Logistic=pb_logreg:model,State rule=pb_baselines:depth_vs_threshold"
for w in "terra_2022|2022-05-07T00:00:00+00:00|2022-05-14T00:00:00+00:00" "ftx_2022|2022-11-06T00:00:00+00:00|2022-11-13T00:00:00+00:00"; do
  IFS='|' read -r name t0 t1 <<< "$w"
  step python pipeline/08_case_study.py --config $C/base.yaml --name partb_$name --start "$t0" --end "$t1" \
       --runs "$RUNS" --price-col close --measure-col measure --ylabel 'trades\nper min' \
       --measure-label "trades per minute" --line-label "surge line (past 7 days, 99th percentile)" \
       --scope "Binance spot, test quarter, frozen recipes, trade-only inputs" --gap-label "no trades / unknown"
done
echo "=== all done $(date)"
git add docs/results/partb docs/results/case_study/partb_* && git commit -m "Part B (exploratory): walk-forward 2021-2025 and Terra/FTX case studies" && \
  git pull --rebase --autostash && GIT_TERMINAL_PROMPT=0 git push
