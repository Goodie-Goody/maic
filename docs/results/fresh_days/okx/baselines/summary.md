# fresh_okx_baselines: pooled over all test months

PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;
event columns are means over folds (warning = score above a cut chosen on training data).

## all rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 45683 | 0.04006 | 0.0959 | 0.0469 | 0.1263 | 2.39 | 0.7641 | 1.0 | 0.443 | 0.12 | 12.924 | 5.517 | 18.0 |
| clock | 45683 | 0.04006 | 0.0925 | 0.0355 | 0.1899 | 2.31 | 0.6351 | 1.0 | 0.164 | 0.154 | 1.734 | 3.395 | 26.0 |
| combined | 45683 | 0.04006 | 0.0688 | 0.0293 | 0.0973 | 1.72 | 0.6148 | 1.0 | 0.311 | 0.032 | 38.56 | 47.681 | 25.0 |
| rule:RV_300s:above | 45683 | 0.04006 | 0.0673 | 0.0275 | 0.1005 | 1.68 | 0.6634 | 1.0 | 0.41 | 0.045 | 26.232 | 33.609 | 20.0 |
| rule:book_depth_2bps_min:below | 45683 | 0.04006 | 0.0641 | 0.0266 | 0.0913 | 1.6 | 0.5925 | 1.0 | 0.328 | 0.047 | 33.57 | 38.592 | 27.0 |
| recent_same | 45683 | 0.04006 | 0.0641 | 0.0168 | 0.1002 | 1.6 | 0.6493 | 1.0 | 0.0 | 0.0 | 4.98 | 31.222 |  |
| recent_other | 45683 | 0.04006 | 0.0491 | 0.0135 | 0.0795 | 1.23 | 0.5468 | 1.0 | 0.197 | 0.08 | 4.35 | 4.507 | 19.5 |
| base_rate | 45683 | 0.04006 | 0.0401 | 0.0134 | 0.0645 | 1.0 | 0.5 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |

## unscheduled rows

| scorer | rows | base_rate | pr_auc | pr_auc_ci_low | pr_auc_ci_high | lift | roc_auc | coverage | event_recall | warning_precision | false_alarms_per_day | pct_time_in_warning | lead_median_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_vs_threshold | 41084 | 0.03215 | 0.081 | 0.0265 | 0.1137 | 2.52 | 0.7601 | 1.0 | 0.404 | 0.106 | 11.567 | 4.932 | 18.0 |
| rule:RV_300s:above | 41084 | 0.03215 | 0.0597 | 0.0261 | 0.0874 | 1.86 | 0.6846 | 1.0 | 0.362 | 0.033 | 27.101 | 32.506 | 20.0 |
| combined | 41084 | 0.03215 | 0.0544 | 0.0261 | 0.0778 | 1.69 | 0.607 | 1.0 | 0.277 | 0.025 | 38.601 | 47.252 | 24.0 |
| recent_same | 41084 | 0.03215 | 0.0487 | 0.0154 | 0.0714 | 1.51 | 0.6442 | 1.0 | 0.043 | 0.013 | 5.363 | 30.591 | 16.0 |
| rule:book_depth_2bps_min:below | 41084 | 0.03215 | 0.0479 | 0.0193 | 0.071 | 1.49 | 0.57 | 1.0 | 0.383 | 0.045 | 34.209 | 38.319 | 27.0 |
| recent_other | 41084 | 0.03215 | 0.038 | 0.0096 | 0.0721 | 1.18 | 0.5376 | 1.0 | 0.149 | 0.054 | 4.276 | 3.619 | 22.0 |
| clock | 41084 | 0.03215 | 0.0374 | 0.0066 | 0.082 | 1.16 | 0.5566 | 1.0 | 0.0 |  | 0.0 | 0.012 |  |
| base_rate | 41084 | 0.03215 | 0.0322 | 0.009 | 0.055 | 1.0 | 0.5 | 1.0 | 0.0 |  | 0.0 | 0.0 |  |
