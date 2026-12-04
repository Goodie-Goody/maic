# v2r_severe_depth_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3176772 | 0.01442 | 0.0466 | 0.0403 | 0.0528 | 3.23 | 0.7583 | 1.0 | 0.483 | 0.067 | 7.945 | 4.537 | 13.286 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2856175 | 0.00937 | 0.0356 | 0.0302 | 0.0414 | 3.8 | 0.7659 | 1.0 | 0.449 | 0.05 | 7.069 | 3.936 | 14.607 |
