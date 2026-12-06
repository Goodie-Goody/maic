# pb_xgboost: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 7048525 | 0.03066 | 0.0878 | 0.0834 | 0.0919 | 2.86 | 0.7295 | 1.0 | 0.547 | 0.096 | 14.455 | 7.576 | 17.694 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 6334166 | 0.02644 | 0.0637 | 0.0605 | 0.0667 | 2.41 | 0.7125 | 1.0 | 0.476 | 0.086 | 12.57 | 5.642 | 14.5 |
