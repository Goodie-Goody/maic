#!/usr/bin/env bash
# Rebuild everything downstream of the labels with the FROZEN settings (4 Dec 2026 bug fix:
# a zero stress line = unknown, not calm; also refreshes false alarms per day after the review fix).
# Order: labels -> event impact -> baselines -> frozen models + LSTM -> robustness -> reports
# -> case study -> push. A failing step is logged and the rest carries on.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
C=configs/v2_base.yaml
FROZEN="v2_xgboost_both_rel v2_logreg_both_rel v2_lstm_both_rel"
step() { echo "=== $*"; "$@" || echo "!!! step failed: $*"; }

step python pipeline/03_make_labels.py --config $C
step python pipeline/03_make_labels.py --config $C --variants all
step python pipeline/03d_event_impact.py --config $C
step python pipeline/04_train.py --config configs/v2_baselines.yaml
step python pipeline/04b_summarise.py --name v2_baselines
for m in $FROZEN; do
  step python pipeline/04_train.py --config configs/$m.yaml
  step python pipeline/04b_summarise.py --name $m
done
for v in severe_duration severe_depth bid_side clock_adjusted; do
  for r in baselines xgboost logreg; do step python pipeline/04_train.py --config configs/robust/$v/$r.yaml; done
  for n in baselines xgboost_both_rel logreg_both_rel; do
    step python pipeline/04b_summarise.py --name v2r_${v}_$n --out docs/results/robust/$v/$n
  done
  step python pipeline/05_report.py --config configs/robust/$v/baselines.yaml --baselines v2r_${v}_baselines \
       --models v2r_${v}_xgboost_both_rel v2r_${v}_logreg_both_rel --out docs/results/robust/$v/report
done
step python pipeline/05_report.py --config $C --models $FROZEN
for b in 360 4320; do
  step python pipeline/05_report.py --config $C --models $FROZEN --block-minutes $b --out docs/results/report_block$b
  step python pipeline/05_report.py --config configs/robust/bid_side/baselines.yaml --baselines v2r_bid_side_baselines \
       --models v2r_bid_side_xgboost_both_rel v2r_bid_side_logreg_both_rel --block-minutes $b \
       --out docs/results/robust/bid_side/report_block$b
done
step python pipeline/08_case_study.py --config $C
echo "=== push"
git add docs && git commit -m "rerun after label fix (zero stress line = unknown)" && \
  git pull --rebase --autostash && GIT_TERMINAL_PROMPT=0 git push
echo "=== all done"
