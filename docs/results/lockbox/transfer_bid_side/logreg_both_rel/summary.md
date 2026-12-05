# lb_transfer_bid_side_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 890278 | 0.01857 | 0.063 | 0.0547 | 0.0725 | 3.39 | 0.7707 | 1.0 | 0.482 | 0.065 | 11.261 | 8.435 | 17.0 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 800021 | 0.01542 | 0.0561 | 0.0475 | 0.0662 | 3.64 | 0.7703 | 1.0 | 0.447 | 0.058 | 10.375 | 7.588 | 16.857 |
