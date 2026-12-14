# fresh_dev_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 83720 | 0.03082 | 0.2322 | 0.12 | 0.3173 | 7.53 | 0.8212 | 1.0 | 0.349 | 0.194 | 4.782 | 2.857 | 22.0 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 75380 | 0.02353 | 0.1083 | 0.0088 | 0.194 | 4.6 | 0.7953 | 1.0 | 0.233 | 0.173 | 2.369 | 1.069 | 15.0 |
