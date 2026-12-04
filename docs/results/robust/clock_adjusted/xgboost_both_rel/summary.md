# v2r_clock_adjusted_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3117150 | 0.02223 | 0.0654 | 0.058 | 0.0736 | 2.94 | 0.7243 | 1.0 | 0.469 | 0.078 | 11.764 | 6.317 | 17.179 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2801369 | 0.0191 | 0.0542 | 0.0475 | 0.0612 | 2.84 | 0.7151 | 1.0 | 0.399 | 0.073 | 9.697 | 4.84 | 14.393 |
