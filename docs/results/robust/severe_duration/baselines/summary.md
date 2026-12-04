# v2r_severe_duration_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3240776 | 0.00795 | 0.0414 | 0.0339 | 0.055 | 5.21 | 0.7273 | 1.0 | 0.212 | 0.065 | 1.149 | 2.212 | 25.808 |
| depth_vs_threshold | 3240776 | 0.00795 | 0.0367 | 0.0322 | 0.0411 | 4.61 | 0.7705 | 0.997 | 0.593 | 0.073 | 5.263 | 2.382 | 12.893 |
| rule:RV_300s:above | 3240776 | 0.00795 | 0.0167 | 0.0132 | 0.022 | 2.1 | 0.6456 | 1.0 | 0.247 | 0.028 | 4.619 | 3.616 | 12.269 |
| base_rate | 3240776 | 0.00795 | 0.0074 | 0.0065 | 0.0085 | 0.92 | 0.4771 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2913529 | 0.00485 | 0.0294 | 0.0251 | 0.0345 | 6.06 | 0.7995 | 0.997 | 0.581 | 0.057 | 4.01 | 2.029 | 13.286 |
| rule:RV_300s:above | 2913529 | 0.00485 | 0.0137 | 0.0097 | 0.0197 | 2.83 | 0.6442 | 1.0 | 0.26 | 0.024 | 3.971 | 3.33 | 13.0 |
| clock | 2913529 | 0.00485 | 0.0068 | 0.0052 | 0.0086 | 1.39 | 0.594 | 1.0 | 0.004 | 0.005 | 0.11 | 0.166 | 19.0 |
| base_rate | 2913529 | 0.00485 | 0.0041 | 0.0035 | 0.0051 | 0.85 | 0.4388 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
