# v2r_bid_side_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3240737 | 0.02012 | 0.0638 | 0.0571 | 0.0714 | 3.17 | 0.7679 | 1.0 | 0.478 | 0.073 | 10.538 | 7.378 | 15.179 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2913538 | 0.01501 | 0.0529 | 0.0464 | 0.0609 | 3.52 | 0.7751 | 1.0 | 0.441 | 0.06 | 9.724 | 6.624 | 14.929 |
