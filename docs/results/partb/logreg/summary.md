# pb_logreg: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 7048525 | 0.03066 | 0.0667 | 0.0639 | 0.0692 | 2.18 | 0.7195 | 1.0 | 0.588 | 0.076 | 18.945 | 13.959 | 16.778 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 6334166 | 0.02644 | 0.0592 | 0.0565 | 0.0617 | 2.24 | 0.7188 | 1.0 | 0.553 | 0.067 | 18.237 | 12.96 | 15.861 |
