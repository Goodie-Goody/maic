# v2r_severe_duration_logreg_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3230906 | 0.00798 | 0.0377 | 0.0318 | 0.0445 | 4.73 | 0.7972 | 1.0 | 0.477 | 0.059 | 5.421 | 2.976 | 11.786 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2904687 | 0.00487 | 0.0315 | 0.0256 | 0.039 | 6.48 | 0.8155 | 1.0 | 0.461 | 0.043 | 4.779 | 2.556 | 12.577 |
