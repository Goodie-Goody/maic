# OKX lock box: design (fixed 5 Dec 2026, BEFORE opening)

OKX has been hidden from every model, cut and choice since the start of v2 (`holdout_venues: [okx]`).
This page fixes what we run on it and how we read it, before anyone sees a number. It is run
**once**, by `pipeline/11_lockbox.sh`, which refuses to run a second time. Anything changed after
opening is logged in ITERATIONS.md as a change made after seeing the lock box.

## What is tested

The frozen setup only: `v2_xgboost_both_rel`, `v2_logreg_both_rel` and the baselines
(`v2_baselines`), with every setting unchanged. Same monthly walk-forward folds; a fold runs only
if it has OKX test rows. **OKX is scored on April–November 2026 only**: before April its book
cannot be rebuilt (DATA_REPORT, decision 1 Dec 2026), so those minutes are unknown and drop out.

| Run | Trains on | Scores | Question |
|---|---|---|---|
| **A. Transfer (main)** | Binance + Bybit only | OKX | Does what we learned carry over to a venue the models never saw? |
| B. Pooled | Binance + Bybit + OKX (past only) | OKX | Same recipe with OKX's own history added |
| C. Transfer, bid-side target | Binance + Bybit only | OKX | Does the bid-side result (our clearest model win) replicate? |

Warning cuts are chosen exactly as before (models: last training month; baselines: training data),
so in A and C no OKX data touches any fitted number. The HMM baseline is fitted per series, so it has
no OKX fit in A and C and is reported only in B. The money simulation is not rerun on OKX: round 1
and round 2 found no reaction that pays even with perfect foresight on the development venues.

## How results are read (claims from the development venues, and what counts as "holds")

Same report as the main study (`pipeline/05_report.py`): PR-AUC lift with 1-day block bootstrap,
paired differences, same-alarm-budget comparison, event metrics, all rows and unscheduled rows.

| Development claim | Holds on OKX if (run A unless stated) |
|---|---|
| 1. Models beat the clock on all rows | paired XGBoost − clock PR-AUC interval above zero |
| 2. Off-schedule, models are not clearly better than the state rule | XGBoost − state rule interval includes zero, or is above zero (then reported as stronger than on development) |
| 3. Bid-side target: models beat the state rule off-schedule | run C: XGBoost − state rule and logreg − state rule intervals above zero (unscheduled rows) |
| 4. At equal alarm budget the state rule catches more events | same-budget event recall, state rule ≥ models at 1/2/5% |

Each claim is reported as **holds / weaker / reversed**, with the interval, whatever the outcome.
OKX has fewer known minutes (about 37–40% of its period) and fewer events (about 190–250 clean per
series), so wide intervals are expected and will be stated as such, not explained away.
