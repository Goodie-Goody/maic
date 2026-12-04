# v2r_severe_duration_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3240776 | 0.00795 | 0.073 | 0.0613 | 0.0898 | 9.18 | 0.8034 | 1.0 | 0.351 | 0.141 | 2.599 | 1.603 | 22.071 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2913529 | 0.00485 | 0.029 | 0.0212 | 0.0403 | 5.98 | 0.7469 | 1.0 | 0.182 | 0.155 | 1.346 | 0.767 | 11.964 |
