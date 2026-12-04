# v2_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3218257 | 0.02317 | 0.0658 | 0.0589 | 0.0717 | 2.84 | 0.7518 | 1.0 | 0.562 | 0.083 | 13.175 | 7.773 | 15.179 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2895913 | 0.01561 | 0.0489 | 0.0423 | 0.0558 | 3.13 | 0.7558 | 1.0 | 0.509 | 0.06 | 12.166 | 6.919 | 15.0 |
