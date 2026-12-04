# v2r_severe_depth_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3176772 | 0.01442 | 0.1069 | 0.0911 | 0.1248 | 7.41 | 0.7767 | 1.0 | 0.347 | 0.144 | 3.875 | 2.36 | 21.571 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2856175 | 0.00937 | 0.0359 | 0.0285 | 0.0462 | 3.84 | 0.7163 | 1.0 | 0.141 | 0.088 | 2.116 | 0.979 | 13.458 |
