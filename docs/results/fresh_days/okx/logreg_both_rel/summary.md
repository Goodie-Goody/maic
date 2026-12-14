# fresh_okx_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 45683 | 0.04006 | 0.1186 | 0.0726 | 0.1425 | 2.96 | 0.8001 | 1.0 | 0.574 | 0.118 | 17.242 | 10.177 | 18.0 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 41084 | 0.03215 | 0.0954 | 0.0536 | 0.114 | 2.97 | 0.7977 | 1.0 | 0.532 | 0.101 | 16.158 | 9.086 | 18.0 |
