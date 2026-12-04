# v2r_clock_adjusted_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 3117150 | 0.02223 | 0.0583 | 0.0539 | 0.0625 | 2.62 | 0.7212 | 1.0 | 0.612 | 0.086 | 15.701 | 6.752 | 17.357 |
| clock | 3117150 | 0.02223 | 0.0403 | 0.035 | 0.0487 | 1.81 | 0.5967 | 1.0 | 0.163 | 0.055 | 2.887 | 4.876 | 20.25 |
| rule:RV_300s:above | 3117150 | 0.02223 | 0.0319 | 0.028 | 0.0378 | 1.44 | 0.583 | 1.0 | 0.374 | 0.043 | 12.814 | 11.292 | 14.75 |
| base_rate | 3117150 | 0.02223 | 0.0208 | 0.0191 | 0.0237 | 0.93 | 0.4728 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2801369 | 0.0191 | 0.0542 | 0.0497 | 0.0586 | 2.84 | 0.7326 | 1.0 | 0.593 | 0.079 | 15.202 | 6.524 | 17.107 |
| rule:RV_300s:above | 2801369 | 0.0191 | 0.0285 | 0.025 | 0.0339 | 1.49 | 0.5875 | 1.0 | 0.363 | 0.04 | 12.581 | 10.653 | 14.071 |
| clock | 2801369 | 0.0191 | 0.0238 | 0.0211 | 0.0272 | 1.25 | 0.5502 | 1.0 | 0.051 | 0.042 | 1.108 | 1.284 | 11.077 |
| base_rate | 2801369 | 0.0191 | 0.018 | 0.0162 | 0.0205 | 0.94 | 0.4749 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
