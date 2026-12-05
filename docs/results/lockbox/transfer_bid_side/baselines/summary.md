# lb_transfer_bid_side_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 890278 | 0.01857 | 0.0437 | 0.0381 | 0.0501 | 2.35 | 0.6679 | 1.0 | 0.373 | 0.107 | 5.132 | 3.296 | 14.0 |
| clock | 890278 | 0.01857 | 0.043 | 0.0357 | 0.0573 | 2.32 | 0.6503 | 1.0 | 0.115 | 0.052 | 1.935 | 3.794 | 19.714 |
| rule:RV_300s:above | 890278 | 0.01857 | 0.039 | 0.0328 | 0.0467 | 2.1 | 0.67 | 1.0 | 0.293 | 0.057 | 5.873 | 4.174 | 11.286 |
| base_rate | 890278 | 0.01857 | 0.0174 | 0.0153 | 0.021 | 0.94 | 0.4746 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 800021 | 0.01542 | 0.0373 | 0.0321 | 0.0444 | 2.42 | 0.6643 | 1.0 | 0.34 | 0.092 | 4.778 | 3.103 | 14.786 |
| rule:RV_300s:above | 800021 | 0.01542 | 0.0357 | 0.0291 | 0.0428 | 2.32 | 0.6814 | 1.0 | 0.294 | 0.054 | 5.457 | 3.744 | 12.0 |
| clock | 800021 | 0.01542 | 0.0229 | 0.0198 | 0.0282 | 1.48 | 0.5968 | 1.0 | 0.032 | 0.045 | 0.544 | 0.409 | 17.3 |
| base_rate | 800021 | 0.01542 | 0.0147 | 0.0123 | 0.0181 | 0.95 | 0.4762 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
