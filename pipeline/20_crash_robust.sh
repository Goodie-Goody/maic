#!/usr/bin/env bash
# Development runs of docs/results/CRASH_ROBUST_DESIGN.md. Needs the feature store in configs/v2_base.yaml
# and v2's saved scores under results/. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=docs/results/crash_robust
python pipeline/03_make_labels.py --config configs/v3/labels.yaml --variants repeats_unknown repeats_stress
for c in baselines xgboost_r0 xgboost_r1 xgboost_r2 xgboost_r3 stress_baselines stress_xgboost_r3; do
  python pipeline/04_train.py --config configs/v3/$c.yaml
done
python pipeline/05_report.py --config configs/v3/base.yaml --baselines v3_baselines \
  --models v2_xgboost_both_rel v3_xgboost_r0 v3_xgboost_r1 v3_xgboost_r2 v3_xgboost_r3 \
  --against v2_xgboost_both_rel v3_xgboost_r0 v3_xgboost_r1 v3_xgboost_r2 --n-boot 500 --out $OUT/report
python pipeline/05_report.py --config configs/v3/stress_baselines.yaml --baselines v3s_baselines \
  --models v3s_xgboost_r3 --n-boot 500 --out $OUT/report_stress
