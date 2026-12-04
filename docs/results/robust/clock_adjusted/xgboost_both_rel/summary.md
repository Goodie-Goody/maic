# v2r_clock_adjusted_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3127017 | 0.02216 | 0.0662 | 0.0584 | 0.0748 | 2.99 | 0.7278 | 1.0 | 0.503 | 0.078 | 11.986 | 6.685 | 17.929 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2810208 | 0.01904 | 0.0543 | 0.0472 | 0.0618 | 2.85 | 0.7182 | 1.0 | 0.435 | 0.072 | 8.921 | 5.114 | 14.714 |
