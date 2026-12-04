# v2r_severe_duration_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3240776 | 0.00795 | 0.0378 | 0.0319 | 0.0445 | 4.75 | 0.7978 | 1.0 | 0.509 | 0.06 | 5.37 | 3.111 | 11.607 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2913529 | 0.00485 | 0.0314 | 0.0255 | 0.0388 | 6.46 | 0.8153 | 1.0 | 0.495 | 0.044 | 4.264 | 2.664 | 12.5 |
