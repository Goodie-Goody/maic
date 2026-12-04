# v2r_bid_side_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3240737 | 0.02012 | 0.0608 | 0.0545 | 0.0681 | 3.02 | 0.6871 | 1.0 | 0.163 | 0.064 | 2.349 | 4.029 | 21.75 |
| depth_vs_threshold | 3240737 | 0.02012 | 0.0483 | 0.0435 | 0.053 | 2.4 | 0.6868 | 1.0 | 0.512 | 0.09 | 10.229 | 4.945 | 15.964 |
| rule:RV_300s:above | 3240737 | 0.02012 | 0.038 | 0.033 | 0.044 | 1.89 | 0.6172 | 1.0 | 0.337 | 0.05 | 8.457 | 6.678 | 14.357 |
| base_rate | 3240737 | 0.02012 | 0.0192 | 0.0172 | 0.0222 | 0.95 | 0.4792 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2913538 | 0.01501 | 0.0375 | 0.0331 | 0.042 | 2.5 | 0.6852 | 1.0 | 0.47 | 0.075 | 9.407 | 4.568 | 15.821 |
| rule:RV_300s:above | 2913538 | 0.01501 | 0.033 | 0.0278 | 0.04 | 2.2 | 0.6348 | 1.0 | 0.315 | 0.041 | 8.214 | 6.224 | 14.036 |
| clock | 2913538 | 0.01501 | 0.0243 | 0.0214 | 0.0276 | 1.62 | 0.6091 | 1.0 | 0.036 | 0.052 | 0.553 | 0.494 | 14.542 |
| base_rate | 2913538 | 0.01501 | 0.0143 | 0.0122 | 0.0169 | 0.95 | 0.4786 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
