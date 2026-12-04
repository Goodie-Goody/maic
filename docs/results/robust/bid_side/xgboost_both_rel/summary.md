# v2r_bid_side_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3240737 | 0.02012 | 0.0828 | 0.0743 | 0.0915 | 4.12 | 0.7648 | 1.0 | 0.407 | 0.091 | 8.876 | 6.044 | 18.143 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2913538 | 0.01501 | 0.0506 | 0.0433 | 0.0587 | 3.37 | 0.739 | 1.0 | 0.306 | 0.073 | 6.643 | 4.058 | 14.423 |
