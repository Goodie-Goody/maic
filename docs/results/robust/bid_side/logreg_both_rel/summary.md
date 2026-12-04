# v2r_bid_side_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3250604 | 0.02005 | 0.0634 | 0.057 | 0.0711 | 3.16 | 0.7671 | 1.0 | 0.493 | 0.07 | 10.498 | 7.634 | 14.214 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2922377 | 0.01496 | 0.0525 | 0.0461 | 0.0606 | 3.51 | 0.7744 | 1.0 | 0.458 | 0.058 | 8.704 | 6.852 | 13.679 |
