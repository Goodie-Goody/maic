# v2r_severe_depth_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3242075 | 0.01413 | 0.1053 | 0.0904 | 0.1222 | 7.45 | 0.7784 | 1.0 | 0.343 | 0.136 | 3.391 | 2.097 | 21.786 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2914868 | 0.00918 | 0.0358 | 0.0284 | 0.0462 | 3.9 | 0.7195 | 1.0 | 0.146 | 0.102 | 1.496 | 0.779 | 13.958 |
