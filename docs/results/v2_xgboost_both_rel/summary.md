# v2_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3218257 | 0.02317 | 0.1475 | 0.1335 | 0.1654 | 6.37 | 0.7798 | 1.0 | 0.339 | 0.156 | 4.246 | 2.671 | 21.0 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2895913 | 0.01561 | 0.0505 | 0.0416 | 0.0599 | 3.23 | 0.7259 | 1.0 | 0.161 | 0.144 | 1.864 | 0.808 | 13.929 |
