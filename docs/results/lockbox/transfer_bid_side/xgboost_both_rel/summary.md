# lb_transfer_bid_side_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 890278 | 0.01857 | 0.0689 | 0.0554 | 0.0833 | 3.71 | 0.7569 | 1.0 | 0.384 | 0.069 | 10.512 | 8.015 | 17.857 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 800021 | 0.01542 | 0.0528 | 0.0443 | 0.0634 | 3.42 | 0.7407 | 1.0 | 0.314 | 0.072 | 8.063 | 5.45 | 16.786 |
