# v2_logreg_trade_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3228124 | 0.0231 | 0.0522 | 0.0457 | 0.0596 | 2.26 | 0.7104 | 1.0 | 0.41 | 0.056 | 13.317 | 12.862 | 14.964 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904752 | 0.01556 | 0.0403 | 0.0341 | 0.0485 | 2.59 | 0.7124 | 1.0 | 0.405 | 0.044 | 11.542 | 12.076 | 12.0 |
