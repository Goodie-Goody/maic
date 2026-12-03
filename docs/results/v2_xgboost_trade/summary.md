# v2_xgboost_trade: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3228124 | 0.0231 | 0.1141 | 0.1019 | 0.1294 | 4.94 | 0.7237 | 1.0 | 0.254 | 0.156 | 3.394 | 2.866 | 23.036 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904752 | 0.01556 | 0.0296 | 0.0254 | 0.0352 | 1.9 | 0.6386 | 1.0 | 0.072 | 0.118 | 1.129 | 0.555 | 12.625 |
