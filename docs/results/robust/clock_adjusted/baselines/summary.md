# v2r_clock_adjusted_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 3127017 | 0.02216 | 0.0583 | 0.0539 | 0.0625 | 2.63 | 0.7212 | 0.997 | 0.612 | 0.086 | 14.932 | 6.752 | 17.357 |
| clock | 3127017 | 0.02216 | 0.0402 | 0.0349 | 0.0485 | 1.81 | 0.5967 | 1.0 | 0.163 | 0.055 | 2.748 | 4.876 | 20.25 |
| rule:RV_300s:above | 3127017 | 0.02216 | 0.0314 | 0.0275 | 0.0372 | 1.42 | 0.5816 | 1.0 | 0.382 | 0.042 | 12.408 | 11.838 | 15.179 |
| base_rate | 3127017 | 0.02216 | 0.0208 | 0.0191 | 0.0237 | 0.94 | 0.4748 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2810208 | 0.01904 | 0.0542 | 0.0497 | 0.0586 | 2.84 | 0.7326 | 0.997 | 0.593 | 0.079 | 12.982 | 6.524 | 17.107 |
| rule:RV_300s:above | 2810208 | 0.01904 | 0.028 | 0.0246 | 0.0333 | 1.47 | 0.586 | 1.0 | 0.368 | 0.039 | 10.96 | 11.188 | 14.357 |
| clock | 2810208 | 0.01904 | 0.0238 | 0.021 | 0.0271 | 1.25 | 0.5502 | 1.0 | 0.051 | 0.042 | 0.948 | 1.284 | 11.077 |
| base_rate | 2810208 | 0.01904 | 0.018 | 0.0162 | 0.0205 | 0.95 | 0.4768 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
