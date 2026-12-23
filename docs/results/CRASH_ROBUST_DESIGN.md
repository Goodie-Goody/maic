# Repeat collapses, crash robustness and a warning log: design (23 Dec 2026, BEFORE any result)

Three changes to the v2 system, fixed here before any of them is run on market data. The v2 results stay as they are:
every new setting defaults to the v2 behaviour. Synthetic data was used to test the code. From the market data, only the
crash windows already committed under `docs/results/case_study/` were looked at.

## What prompted this

1. **Repeat collapses are labelled calm.** A run of 2+ minutes below the stress line that starts within 60 minutes of the
   previous event is not a new event, so the minutes before it get target 0. In the two saved crash windows, 28 of 40 runs
   (10 Oct 2025) and 30 of 44 (4 Dec 2026) are such repeats; 152 and 171 minutes with a collapse at most 30 minutes ahead
   are labelled 0. These windows are extreme; the size over the full sample is not known yet.
2. **The October 2025 miss is not explained by extreme depth.** In the 30 minutes before 20:51 UTC, median 2-bp depth was
   1.7 to 2.3 times the stress line on all six series. Volatility and order flow were not checked. Known weaknesses
   that may or may not matter: the model is never refitted on its last 30 training days; an empty book becomes a missing
   input; trees give a constant score beyond their outermost split.
3. **Nothing can run live.** Fitted models are not saved, minutes without a label are dropped before scoring, and the
   equal-budget tables set each cut with the whole test month.

## Changes

| Setting | v2 (default) | New |
|---|---|---|
| `events.repeats` | `calm`: target 0 before a repeat | `unknown`: no target; `stress`: target 1, and the repeat is an event |
| `refit_full` | false | after the cut is chosen on the last 30 days, fit again on all training rows. The cut is kept |
| `empty_book` | `missing` | `floor`: depth below 1 USDT counts as 1 USDT in the relative inputs. The past-week normal is unchanged |
| `model.name: xgboost_anchored` | - | logistic regression on log(depth / line) as the starting score, trees on top, falling in that input by constraint |
| `model_or_rule` | false | extra score: the higher of the model's and the depth rule's percentile among validation scores |
| `save_models` | false | store model, cut, inputs and versions per fold |

## Runs (`configs/v3/`, 14 development folds, Binance and Bybit)

Main target: `repeats: unknown`. All runs share its rows, including v2's saved scores, so models can be paired.

| Run | Adds |
|---|---|
| `v3_baselines` | the simple rules on this target |
| `v3_xgboost_r0` | nothing: the v2 recipe trained on this target. Against v2's saved scores: the effect of the labels |
| `v3_xgboost_r1` | `refit_full` |
| `v3_xgboost_r2` | + `empty_book: floor` |
| `v3_xgboost_r3` | + `xgboost_anchored`. **Candidate** |

R0 and R3 also give the model-or-rule score. R3 and the baselines are repeated on `repeats: stress`.

## How results are read

All 14 folds have been seen before, so these runs are **exploratory**. They can only decide what goes to the new days.

* Primary: R3 minus R0, paired PR-AUC, all rows, 95% day-block interval. Above zero: better. Including zero: unclear.
* Secondary: the same on unscheduled rows; R3 minus the depth rule; each step alone (R1-R0, R2-R1, R3-R2); recall at 1, 2
  and 5% budgets; model-or-rule against each part.
* The two crash windows are described, not tested. One crash cannot show that a mechanism was fixed.
* R3 goes forward if its primary difference is not below zero. Otherwise R0 does. No other choice is made from these runs.

## New days

**Window:** 14 Dec 2026 00:00 to 14 Jan 2027 00:00 UTC. No result from it may be looked at before the models are frozen
with `pipeline/04c_freeze.py` (training data up to 14 Dec) and the bundle hashes are logged in ITERATIONS.md.
Both the chosen model and R0 are frozen and scored. At v2's rate of about one clean event per series-day, expect about 270
events over nine series.

* Claim 1: chosen model minus R0, paired PR-AUC, all rows, interval above zero.
* Claim 2: chosen model minus the depth rule, all rows, interval above zero.
* Each is reported as holds / weaker / reversed, as in FRESH_DAYS_DESIGN.md.

**Live rule:** one alarm budget, 1% of minutes. Each UTC day's cut is the 99th percentile of the previous seven complete
days of scores, all series pooled, needing 80% of those minutes. Minutes inside a stress run (from its second minute)
neither count towards the cut nor raise an alarm. Without them the cut chosen in training is used and marked.
A warning fires at its second minute above the cut. Every minute is scored before any outcome is attached.

**Warning log:** alarms are only appended. Each records when it was logged. An alarm logged after its 30-minute horizon
ended is marked late: frozen, but not a real-time warning. Outcomes go to a separate file: `event`, `repeat`, `false` or
`unknown`. Repeats and unknowns are reported on their own, never as false alarms.

Input from a second source (the public Crypto LOB Features) is allowed for new days. Say which source was used.
