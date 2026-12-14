# fresh_okx_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 45683 | 0.04006 | 0.202 | 0.1092 | 0.3265 | 5.04 | 0.8112 | 1.0 | 0.393 | 0.207 | 6.021 | 3.579 | 25.5 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 41084 | 0.03215 | 0.1133 | 0.0447 | 0.1476 | 3.52 | 0.7865 | 1.0 | 0.255 | 0.186 | 3.365 | 1.402 | 26.0 |
