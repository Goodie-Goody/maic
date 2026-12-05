# lb_transfer_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 885388 | 0.0246 | 0.0698 | 0.0618 | 0.0778 | 2.84 | 0.7435 | 1.0 | 0.552 | 0.081 | 14.968 | 9.569 | 16.929 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 796945 | 0.017 | 0.0537 | 0.0439 | 0.0637 | 3.16 | 0.752 | 1.0 | 0.532 | 0.062 | 13.79 | 8.551 | 15.571 |
