# v2_xgboost_both: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3228124 | 0.0231 | 0.0952 | 0.0848 | 0.1074 | 4.12 | 0.7081 | 1.0 | 0.26 | 0.153 | 4.343 | 3.383 | 22.25 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904752 | 0.01556 | 0.0284 | 0.0239 | 0.034 | 1.83 | 0.6349 | 1.0 | 0.1 | 0.07 | 2.029 | 1.094 | 12.792 |
