# lb_transfer_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 885388 | 0.0246 | 0.1452 | 0.1283 | 0.1652 | 5.9 | 0.807 | 1.0 | 0.274 | 0.161 | 2.803 | 2.126 | 19.429 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 796945 | 0.017 | 0.0648 | 0.0513 | 0.08 | 3.81 | 0.7691 | 1.0 | 0.113 | 0.174 | 0.802 | 0.361 | 9.143 |
