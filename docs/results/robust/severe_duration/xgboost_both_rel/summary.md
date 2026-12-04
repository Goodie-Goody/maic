# v2r_severe_duration_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3230906 | 0.00798 | 0.0732 | 0.0624 | 0.0905 | 9.17 | 0.8036 | 1.0 | 0.329 | 0.145 | 2.626 | 1.567 | 20.357 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904687 | 0.00487 | 0.0298 | 0.022 | 0.0417 | 6.13 | 0.7477 | 1.0 | 0.157 | 0.159 | 1.492 | 0.754 | 15.458 |
