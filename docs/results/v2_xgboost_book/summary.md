# v2_xgboost_book: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3228124 | 0.0231 | 0.0944 | 0.0838 | 0.1061 | 4.09 | 0.6929 | 1.0 | 0.225 | 0.123 | 4.125 | 3.533 | 22.5 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904752 | 0.01556 | 0.0244 | 0.0209 | 0.0285 | 1.57 | 0.6053 | 1.0 | 0.064 | 0.093 | 1.8 | 1.037 | 14.125 |
