# v2r_clock_adjusted_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3117150 | 0.02223 | 0.0583 | 0.0532 | 0.0641 | 2.62 | 0.7368 | 1.0 | 0.547 | 0.069 | 14.722 | 8.859 | 14.929 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2801369 | 0.0191 | 0.0541 | 0.0485 | 0.06 | 2.83 | 0.7464 | 1.0 | 0.514 | 0.065 | 13.795 | 7.995 | 14.464 |
