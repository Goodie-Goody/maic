# v2r_bid_side_xgboost_both_rel: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 3250604 | 0.02005 | 0.0819 | 0.0732 | 0.0906 | 4.08 | 0.7659 | 1.0 | 0.399 | 0.083 | 7.739 | 4.628 | 19.346 |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model | 2922377 | 0.01496 | 0.0507 | 0.0438 | 0.0589 | 3.38 | 0.7406 | 1.0 | 0.299 | 0.069 | 4.743 | 2.609 | 15.115 |
