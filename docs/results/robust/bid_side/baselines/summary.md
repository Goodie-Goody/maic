# v2r_bid_side_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clock | 3250604 | 0.02005 | 0.0606 | 0.0543 | 0.068 | 3.02 | 0.6871 | 1.0 | 0.165 | 0.064 | 2.261 | 3.971 | 21.786 |
| depth_vs_threshold | 3250604 | 0.02005 | 0.0483 | 0.0435 | 0.053 | 2.41 | 0.6868 | 0.997 | 0.512 | 0.09 | 9.935 | 4.945 | 15.964 |
| rule:RV_300s:above | 3250604 | 0.02005 | 0.0373 | 0.0324 | 0.0431 | 1.86 | 0.6158 | 1.0 | 0.34 | 0.049 | 8.567 | 7.521 | 14.607 |
| base_rate | 3250604 | 0.02005 | 0.0193 | 0.0173 | 0.0227 | 0.96 | 0.4811 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 2922377 | 0.01496 | 0.0375 | 0.0331 | 0.042 | 2.5 | 0.6852 | 0.997 | 0.47 | 0.075 | 8.212 | 4.568 | 15.821 |
| rule:RV_300s:above | 2922377 | 0.01496 | 0.0324 | 0.0272 | 0.039 | 2.16 | 0.6334 | 1.0 | 0.318 | 0.04 | 7.509 | 7.05 | 14.036 |
| clock | 2922377 | 0.01496 | 0.0242 | 0.0213 | 0.0275 | 1.62 | 0.609 | 1.0 | 0.036 | 0.052 | 0.468 | 0.471 | 14.542 |
| base_rate | 2922377 | 0.01496 | 0.0144 | 0.0125 | 0.0173 | 0.96 | 0.4805 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
