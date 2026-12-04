# v2r_severe_duration_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3230906 | 0.00798 | 0.0416 | 0.0341 | 0.0552 | 5.21 | 0.7273 | 1.0 | 0.212 | 0.065 | 1.194 | 2.212 | 25.808 |
| depth_vs_threshold | 3230906 | 0.00798 | 0.0367 | 0.0322 | 0.0411 | 4.6 | 0.7705 | 1.0 | 0.593 | 0.073 | 5.488 | 2.382 | 12.893 |
| rule:RV_300s:above | 3230906 | 0.00798 | 0.017 | 0.0134 | 0.0222 | 2.13 | 0.647 | 1.0 | 0.24 | 0.028 | 4.707 | 3.456 | 12.269 |
| base_rate | 3230906 | 0.00798 | 0.0074 | 0.0065 | 0.0085 | 0.92 | 0.4758 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2904687 | 0.00487 | 0.0294 | 0.0252 | 0.0345 | 6.04 | 0.7995 | 1.0 | 0.581 | 0.057 | 4.647 | 2.029 | 13.286 |
| rule:RV_300s:above | 2904687 | 0.00487 | 0.014 | 0.0098 | 0.0201 | 2.89 | 0.6454 | 1.0 | 0.257 | 0.024 | 4.498 | 3.179 | 12.769 |
| clock | 2904687 | 0.00487 | 0.0068 | 0.0052 | 0.0087 | 1.39 | 0.594 | 1.0 | 0.004 | 0.005 | 0.126 | 0.166 | 19.0 |
| base_rate | 2904687 | 0.00487 | 0.0041 | 0.0035 | 0.0051 | 0.85 | 0.4375 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
