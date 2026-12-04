# v2r_clock_adjusted_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3127017 | 0.02216 | 0.0583 | 0.0532 | 0.0642 | 2.63 | 0.7373 | 1.0 | 0.552 | 0.069 | 14.05 | 9.119 | 15.357 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2810208 | 0.01904 | 0.054 | 0.0484 | 0.06 | 2.84 | 0.7468 | 1.0 | 0.517 | 0.065 | 11.82 | 8.254 | 14.321 |
