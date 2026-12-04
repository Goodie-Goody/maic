# v2_lstm_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3228124 | 0.0231 | 0.08 | 0.0732 | 0.0866 | 3.46 | 0.7376 | 1.0 | 0.348 | 0.093 | 5.541 | 4.071 | 16.643 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904752 | 0.01556 | 0.0378 | 0.0317 | 0.0431 | 2.43 | 0.7101 | 1.0 | 0.249 | 0.057 | 4.278 | 3.024 | 13.857 |
