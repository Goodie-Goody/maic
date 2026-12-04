# v2_lstm_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3218257 | 0.02317 | 0.0818 | 0.075 | 0.0881 | 3.53 | 0.7384 | 1.0 | 0.363 | 0.093 | 6.146 | 4.406 | 16.893 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2895913 | 0.01561 | 0.0387 | 0.0329 | 0.0448 | 2.48 | 0.7065 | 1.0 | 0.271 | 0.059 | 5.197 | 3.283 | 13.107 |
