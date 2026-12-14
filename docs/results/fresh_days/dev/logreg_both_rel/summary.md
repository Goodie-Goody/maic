# fresh_dev_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 83720 | 0.03082 | 0.0939 | 0.0273 | 0.1251 | 3.05 | 0.7976 | 1.0 | 0.535 | 0.11 | 12.952 | 7.445 | 18.5 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 75380 | 0.02353 | 0.0758 | 0.0148 | 0.1109 | 3.22 | 0.8133 | 1.0 | 0.517 | 0.085 | 11.882 | 6.535 | 19.0 |
