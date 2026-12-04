# v2r_severe_depth_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3176772 | 0.01442 | 0.0609 | 0.052 | 0.0735 | 4.23 | 0.7041 | 1.0 | 0.228 | 0.087 | 1.584 | 2.829 | 25.036 |
| depth_vs_threshold | 3176772 | 0.01442 | 0.0442 | 0.0407 | 0.0482 | 3.07 | 0.7161 | 1.0 | 0.53 | 0.084 | 7.508 | 3.35 | 10.821 |
| rule:RV_300s:above | 3176772 | 0.01442 | 0.0264 | 0.0223 | 0.0319 | 1.83 | 0.6293 | 1.0 | 0.289 | 0.039 | 6.79 | 5.038 | 12.536 |
| base_rate | 3176772 | 0.01442 | 0.0132 | 0.0118 | 0.0147 | 0.92 | 0.4638 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2856175 | 0.00937 | 0.032 | 0.028 | 0.0363 | 3.42 | 0.7266 | 1.0 | 0.454 | 0.06 | 6.569 | 2.913 | 11.25 |
| rule:RV_300s:above | 2856175 | 0.00937 | 0.02 | 0.0161 | 0.0256 | 2.14 | 0.6244 | 1.0 | 0.314 | 0.03 | 6.544 | 4.658 | 12.929 |
| clock | 2856175 | 0.00937 | 0.0126 | 0.0106 | 0.0147 | 1.35 | 0.5759 | 1.0 | 0.0 | 0.0 | 0.021 | 0.022 |  |
| base_rate | 2856175 | 0.00937 | 0.0083 | 0.0073 | 0.0097 | 0.88 | 0.4511 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
