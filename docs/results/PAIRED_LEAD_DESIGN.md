# Does XGBoost warn earlier on the same events?

Exploratory design, 19 December 2026. Base: `v2` at `8a40975`. The published development summaries informed this question. Freeze this file before running the comparison. Record deviations and null results in `ITERATIONS.md`.

The report compares median lead among each method's hits. Different events can produce different medians even when both methods fire together on every shared hit. Compare the same events, then count misses to measure how often users get advance notice.

Synthetic check: use 400 one-minute rows in one fold for one series. Start events at minutes 50, 110 and 170. Give A scores of one at 39, 40, 84 and 85, and B at 39, 40, 167 and 168. Set all other scores to zero. At 1%, A leads by 10 and 25 minutes, B by 10 and 2. Both evaluators return medians of 17.5 and 6 minutes. Both methods warn 10 minutes before the only shared hit. This example says nothing about the size or direction of the effect in market data.

## Population and inputs

Use the 14 development folds in `configs/v2_base.yaml`, October 2025 through November 2026. Include BTC, ETH and SOL on Binance and Bybit. Exclude OKX and December 2026. Keep the original target, model and splits.

| Input | Required fields |
|---|---|
| `results/v2_baselines/fold_*/scores.parquet` | `fold`, `asset`, `time`, `depth_vs_threshold`, `unscheduled`, `y_true` |
| `results/v2_xgboost_both_rel/fold_*/scores.parquet` | `fold`, `asset`, `time`, `model`, `unscheduled`, `y_true` |
| `docs/labels/clean_events.csv` | `asset`, `start`, `duration_s`. Check against the run's uncensored event starts. |
| Original report runner | Each run's `metrics.json` and the event Parquets under `cfg.events_dir`. A standalone rank replay can use the score files and verified event CSV instead. |
| Operational replay | Both scores before label filtering, per-minute availability and a separate outcome mask. Fixed cuts also require validation scores from the same model and depth rule. |

Use UTC bar ends. Require unique `(asset, time)` within and across folds and unique `(asset, start)` events. Compare both key sets before joining. Stop on duplicates, fold conflicts or disagreement on shared labels or schedule flags. Report missing keys and nonfinite scores by series and fold. Record input hashes, code version and run settings.

## First reproduce the paper

Use the original `pipeline/05_report.py` row order, left join and `budget_warn` ranks, including seed 0 for ties. Reproduce the all-series rows in `docs/results/report/budget.csv` at 1%, 2% and 5% for both methods and subsets. Require agreement at printed precision for recall, median lead, warning time and false alarms. Investigate discrepancies before interpreting new estimates.

Pair the original fires under the original event eligibility rule in `event_metrics_fast`. Show each method's median, the median paired difference and the four detection counts. This isolates event selection before changing thresholds or coverage. Monthly ranks use future scores and serve only as a benchmark.

## Compare three threshold policies

For each scorer pool the six series. Target the fraction of scored minutes above threshold before persistence. Use 1% as primary, 2% and 5% as sensitivity checks.

1. Monthly rank: reproduce the retrospective benchmark above.
2. Fixed: take the empirical (1 − budget) quantile of both methods separately on the model's pre-test validation window. Freeze through the fold. Use the same validation minutes for both. The stored F1 cut cannot substitute for this quantile.
3. Rolling (primary): at 00:00 UTC use the previous seven complete UTC days of scores from this fold's model. Hold the cut for that day. Exclude the first seven days of each fold from all three policy comparisons. Never combine different model versions to initialise a cut.

For fixed and rolling cuts use the smallest score with empirical CDF at least 1 − budget. Flag scores strictly above it. Report boundary ties. Require at least 80% of expected series-minutes with both scores in each calibration window. Reject fixed calibration if training and validation overlap. Record failed windows and omit the corresponding test days for both methods in the common comparison. Never adjust thresholds using achieved test budgets.

For direct comparisons, rank the same input panel over the full month, then evaluate all policies on their common days. Reset after excluded days. If validation scores are absent, compare rolling and monthly ranks alone. Keep this comparison separate from the original paper replay.

Saved scores support a **conditional replay** of rolling cuts on retained rows. `experiment.py:298-299` drops missing targets before scoring. `labels/events.py:252-264` uses future coverage to define those targets. For the operational comparison, compute scores and fires before applying any outcome mask. Keep the original trained models. If those inputs are unavailable, report only the conditional replay and leave operational performance open.

## Match fires and events

Run `warnings_table` separately per policy and series. Fire once at the second consecutive flagged minute. Gaps and fold boundaries reset persistence. Carry state across midnight. Missing scores break that scorer's run. Start policy comparisons after warm-up and require 31 minutes of history within the evaluation period.

For each clean start S, take the earliest confirmed fire in [S − 30 min, S) on the same series. A fire exactly at onset is late. A warning that fired before the window earns no new fire. One fire can cover several starts, as in MAIC. Keep the lead missing for misses.

Use all clean starts inside eligible periods for both methods, including events with missing scores. Report coverage and repeat on complete paired 31-minute histories. For the off-schedule diagnostic, retain the original fires and stratify by `scheduled_events` at onset. Report the paper's filtered-row analysis separately because removing minutes can break persistence.

## Decisions and uncertainty

Primary comparison: rolling 1%, all series, all hours. Report XGBoost minus depth rule. Use a common UTC grid within the recorded evaluation period. Divide flagged minutes by all grid minutes, counting unavailable scores as unflagged. Also report the fraction among finite scores. For conditional replay use only baseline test rows as the grid and label the estimates accordingly.

- Timing: median of paired lead differences in minutes among shared hits. Count earlier, tied and later fires. Only claim earlier warnings **among shared hits** if the lower 95% bound exceeds zero.
- Usefulness: difference in the share of all eligible starts warned at least 10 minutes ahead. Count misses as failures. Report both hit, XGBoost only, rule only and neither at that cutoff and at any lead.
- Cost: report actual flagged minutes, confirmed fires and false alarms per series-day. After firing, use the original target at fire time: zero means false, one means true, null means unassessed. Exclude null targets from false-alarm counts and exposure for both methods. Report unassessed fires separately. Divide false counts by non-null series-minutes / 1,440.

Call the policies comparable in warning time only if both realised shares lie in 0.9% to 1.1% and differ by at most 0.1 percentage point. Claim more useful notice at comparable cost only if the 10-minute lower bound exceeds zero and the false-alarm difference's upper bound is at most zero. Require comparable warning time too. Otherwise describe the tradeoff. A positive timing result alone cannot establish wider coverage.

Resample UTC days with replacement within folds, keeping all series and both methods together. Use 10,000 draws, seed 42, percentile intervals. Assign events to onset day and fires to fire day. Resample after matching. Keep zero-event days for exposure. Report undefined draws; withhold a timing verdict if over 5% lack shared hits. Repeat with circular three-day blocks within folds. These intervals condition on the fitted models and thresholds.

Show recall at 1, 5, 10, 15, 20 and 25 minutes. Treat other budgets, venues, schedule strata and events lasting at least five minutes as descriptive. Do not select a winning cutoff after inspection.

## Checks before interpreting results

- A synthetic example with equal shared fire times and different exclusive hits must give zero paired difference despite different marginal medians.
- Changing scores after midnight must leave that day's rolling cut unchanged. Changing future labels must leave earlier operational fires unchanged.
- Check the 30-minute boundary, onset, a one-minute gap, midnight and a fold change. Verify the four counts sum to the common event denominator.
- Publish aggregate tables and exclusions. Keep per-minute inputs and event-level joins local.
