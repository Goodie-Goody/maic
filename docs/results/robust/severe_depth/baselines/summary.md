# v2r_severe_depth_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3242075 | 0.01413 | 0.0597 | 0.0511 | 0.0722 | 4.22 | 0.7046 | 1.0 | 0.233 | 0.082 | 1.573 | 2.886 | 25.25 |
| depth_vs_threshold | 3242075 | 0.01413 | 0.0442 | 0.0407 | 0.0482 | 3.13 | 0.7161 | 0.98 | 0.53 | 0.084 | 7.093 | 3.35 | 10.821 |
| rule:RV_300s:above | 3242075 | 0.01413 | 0.0245 | 0.0205 | 0.0295 | 1.73 | 0.6232 | 1.0 | 0.301 | 0.036 | 7.742 | 6.915 | 12.893 |
| base_rate | 3242075 | 0.01413 | 0.0132 | 0.0118 | 0.0148 | 0.93 | 0.4724 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2914868 | 0.00918 | 0.032 | 0.028 | 0.0363 | 3.49 | 0.7267 | 0.98 | 0.454 | 0.06 | 5.583 | 2.913 | 11.25 |
| rule:RV_300s:above | 2914868 | 0.00918 | 0.0183 | 0.0148 | 0.0234 | 1.99 | 0.6186 | 1.0 | 0.321 | 0.028 | 6.789 | 6.517 | 13.0 |
| clock | 2914868 | 0.00918 | 0.0123 | 0.0104 | 0.0145 | 1.34 | 0.5768 | 1.0 | 0.0 | 0.0 | 0.018 | 0.023 |  |
| base_rate | 2914868 | 0.00918 | 0.0083 | 0.0072 | 0.0096 | 0.9 | 0.4598 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
