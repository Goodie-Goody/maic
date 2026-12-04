# v2r_severe_depth_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3242075 | 0.01413 | 0.046 | 0.0401 | 0.0515 | 3.26 | 0.7607 | 1.0 | 0.499 | 0.069 | 7.429 | 4.374 | 12.321 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2914868 | 0.00918 | 0.0349 | 0.0298 | 0.0406 | 3.8 | 0.7677 | 1.0 | 0.46 | 0.05 | 5.911 | 3.786 | 13.429 |
