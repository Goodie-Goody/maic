# Reproduce the warning results

Run from the repository root with the project dependencies installed. The [original training machine](https://github.com/Goodie-Goody/maic/pull/98#issuecomment-7872078864) used Python 3.11.2 and XGBoost 3.2.0. The local replay used Python 3.12, Polars 1.37.0 and NumPy 2.5.4. Both runs used XGBoost 3.2.0 and seed 42.

```sh
OMP_NUM_THREADS=8 POLARS_MAX_THREADS=6 python -m pipeline.warning_replay \
  --data /path/to/maic_v2 --results /path/to/scores --out results/warning-replay
```

Use a new output directory. `--data` contains local `features/` and `labels/` trees. `--results` contains `v2_baselines/` and `v2_xgboost_both_rel/`, each with `fold_1/scores.parquet` through `fold_14/scores.parquet`. The model directory also needs `metrics.json`. Use the original scores for the archive check. Regenerating both inputs with the same installation only tests repeatability.

The command runs the [paired comparison](PAIRED_LEAD_DESIGN.md) first. It then fits three models per fold on Binance and Bybit through November 2026. A validation cut mismatch or a maximum score difference above 0.000008 stops the replay. Discard partial output after a failure. The tolerance comes from the version comparison in [ITERATIONS.md](ITERATIONS.md).

| Output | Check |
|---|---|
| `matched_benchmark.csv`, `conditional.csv` | At 1%, monthly ranks give 132 shared hits. Rolling cuts give 131. Both median differences are nine minutes. |
| `warning_pairs.csv`, `warning_schedule.csv`, `warning_tradeoff.csv` | Figure inputs. Each of the 21 allocations should give 2,437 false alarms. The allocation uses monthly test outcomes to set thresholds. |
| `parity.csv` | Maximum absolute difference per fold on rows with known targets. |
| `ablation.csv` | Each model flags 23,340 minutes on the same 280 days. `market` excludes the five calendar inputs. |
| `dispatch.csv`, `placebo.csv` | On 279 complete days, the replay scores minutes before filtering targets. Random placements match the daily number of added alerts. Count `matched_or_beat` (22 of 100). |
| `schedule_differences.csv`, `differences.csv` | Ten-minute recall differences in percentage points. The first compares XGBoost with depth by onset. The second reports left minus right. |

The 95% intervals resample UTC days within folds, keeping all series together (10,000 draws). They condition on fitted scores and decisions. Feedback delays are assumptions. All comparisons use development data.
