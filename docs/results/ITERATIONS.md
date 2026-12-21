# Model iterations (every attempt is recorded here, kept or not)

Development data: Binance + Bybit, 14 monthly walk-forward folds (Oct 2025 – Nov 2026).
OKX stays locked until the final run; it is the clean test of whatever is chosen here.

### 19 Dec 2026: probability calibration and market signals (#94, #95)

Validation calibration reduced the full model's pooled Brier score from 0.114505 to 0.021062. Reversing the training class weight alone gave 0.021197. Calibration beat that correction in 9 of 14 months. Calibrated minus weight-corrected Brier loss was -0.000135 (paired 95% interval [-0.000200, -0.000073]). Outside scheduled windows the difference was -0.000005 [-0.000055, 0.000041]. Within each month, average precision changed by less than 0.000001 after calibration. Pooled average precision rose from 0.151368 to 0.154560 because scores from different months can change order.

We compared 3,216,780 series-minutes with finite relative depth among 3,218,257 known test labels. For each model and month, we fit logistic regression on validation score logits. The hybrid also uses relative depth. The table reports Brier differences from the calibrated full model, multiplied by 1,000,000. Negative values favor the variant. Off-window rows have no scheduled minute in the next 30 minutes (2,894,626 rows).

| Variant | All rows (95% interval) | Off-window (95% interval) |
|---|---:|---:|
| One-minute local depth and flow changes | +4.72 [-16.83, 25.81] | -8.99 [-18.86, 0.40] |
| Previous-minute peer depth | +17.00 [-16.33, 51.80] | +34.07 [20.26, 48.35] |
| Hybrid | +1.75 [-20.27, 22.80] | -14.96 [-33.59, 1.73] |

21 Dec correction: the previous calculation lost peer observations when local history was missing or contained NaN. We now exclude NaNs and join previous-minute totals by symbol and time independently of local history. A direct join to the other venue agreed across 4,482,001 rows. We reran all 14 folds with XGBoost 3.2.0. We omit the earlier exploratory 3.4.1 estimates because this command cannot reproduce them.

Peer depth increased off-window Brier loss. Omitting one month at a time changed the sign of the pooled local difference, but the peer difference stayed positive. Keep the calibrated full model as the reference. These scores do not measure earlier warnings.

We resampled UTC days within each fold, keeping all assets and models together (5,000 draws, seed 42). Percentile intervals condition on fitted scores and omit multiplicity adjustments. They do not account for dependence across days.

Run `python -m maic.signal_audit --data /path/to/data` with the project's dependencies and `xgboost==3.2.0`. The replay used Python 3.12, Polars 1.37.0, NumPy 2.5.4 and scikit-learn 1.9.1. The data root contains `features`, `labels` and `events`. Each fold reports differences from raw `full` or a skip reason for empty or single-class periods. Long-event counts use a fixed 0.5 cutoff. The last line compares pooled scores with `calibrated` for `all` and `off`. `unweighted` reverses the positive-class weight w via p / (p + w(1 - p)). For calibrated minus weight-corrected loss, negate `unweighted.delta_vs_calibrated` and reverse and negate the `ci95` bounds.

### Benchmark runs

| # | Date | Runs | Change | Result (pooled PR-AUC lift; all rows / unscheduled) | Decision |
|---|---|---|---|---|---|
| 0 | 3 Dec | `v2_baselines` | 9 baselines | best: clock 3.8× / depth_vs_threshold 3.0× | the bar to beat |
| 1 | 3 Dec | `v2_{logreg,xgboost}_{trade,book,both}` | raw trade / book inputs + NY clock | best all rows XGB trade 4.9×; best unscheduled logreg trade 2.2×; **no model beats depth_vs_threshold on unscheduled rows**; book inputs weaker than trade inputs | inputs are raw dollars, so the "state vs normal" signal is missing → iteration 2 |
| 2 | 3 Dec | `v2_*_rel` | + relative inputs: log(X / own past-7-day normal) for depth 1/2/5 bps, spread, RV, intensity, volume, ILLIQ; depth vs its stress line; depth change 5 / 15 min | best all rows: XGB both_rel **6.5×** (0.150 [0.135, 0.167]) vs clock 3.8×; best unscheduled: XGB both_rel **3.3×** (0.051 [0.042, 0.060]), logreg both_rel 3.2× vs depth_vs_threshold 3.0× (0.047 [0.041, 0.052]): CIs overlap, paired test pending (05_report). Relative inputs helped every model; book inputs now beat trade inputs; trades + book best. | keep; wait for paired verdicts per venue / series |

## Verdicts after iteration 2 (full report, 3 Dec 23:56; docs/results/report/)

Paired day-block bootstrap of PR-AUC differences (same rows, same resampled days):

* **All rows:** every XGBoost `_rel` model beats both the clock and depth_vs_threshold, pooled and on
  every venue and series (XGB both_rel 0.150 vs clock 0.088, diff +0.062 [+0.054, +0.072]).
* **Unscheduled rows:** no model is significantly better than depth_vs_threshold pooled
  (XGB both_rel +0.004 [-0.002, +0.011], logreg both_rel +0.002 [-0.001, +0.006]: "unclear").
  XGB both_rel is better on Binance (BTC, ETH), unclear on Bybit. Trade-only models are worse.
  All models beat the clock and the RV rule.
* **Same alarm budget (1% of minutes in warning, unscheduled rows):** depth_vs_threshold catches
  53% of events (61% of >= 5-min events), precision 8.0%, 8.4 false alarms per series-day;
  XGB both_rel catches 35% (42%), precision 8.6%, 5.5 false alarms; logreg both_rel 32% (39%).
  The simple state rule warns in many short bursts right before events; the models warn less
  often and catch fewer events.

Reading: the forecastable part of liquidity stress is (1) scheduled timing and (2) the current
state of the book relative to its own recent normal. Machine learning captures both and wins
overall, but beyond the scheduled times it does not add significantly to the one-line state rule
(consistent with Jeon 2026, "state first"). Trade (order-flow) inputs add little.

## Freeze (4 Dec 00:06, decision A)

No more iterations on the development folds. Frozen and carried forward:
`v2_xgboost_both_rel`, `v2_logreg_both_rel`, plus the baselines depth_vs_threshold, clock,
RV rule (and HMM in the main study). Next, with the frozen settings only: robustness targets
(`configs/robust/`), LSTM check, then the OKX lock box once.

## Robustness of the frozen setup (4 Dec, docs/results/robust/)

Frozen models retrained on each robustness target (same inputs, same settings); paired PR-AUC
verdicts vs depth_vs_threshold, pooled:

| Target | All rows: XGB / logreg | Unscheduled: XGB / logreg |
|---|---|---|
| main (for reference) | better / better | unclear / unclear |
| severe_duration (>= 5 min) | better / unclear | unclear / unclear |
| severe_depth (0.5% line) | better / unclear | unclear / unclear |
| bid_side (buyers vanish) | better / better | **better / better** (both venues; XGB on 5 of 6 series, logreg on all 6) |
| clock_adjusted | better / unclear | unclear / unclear |

* The main pattern holds on every target: models win overall (scheduled timing + state), tie the
  state rule off-schedule.
* **Exception: buyer-side stress.** Off-schedule both models beat the state rule clearly
  (XGB +0.013 [+0.008, +0.020], logreg +0.015 [+0.012, +0.020]) on Binance and Bybit and on
  nearly every series: when buyers vanish, the trade inputs carry warning the book state lacks.
* At the same alarm budget (1% of time) the state rule still catches more events on every target.

## Stationarity (docs/results/stationarity.md)

314 of 318 input-series ADF tests pass (p < 0.05) on the full sample. The 4 failures are the raw
spread (mean and last) on SOL, Binance and Bybit: SOL's spread sits at one price tick, so in bps it
drifts with SOL's price. The relative spread input (vs its past-week normal) passes. Not changed
(frozen); reported, and a no-raw-spread sensitivity run can be added.

## Planned checks after the freeze (not new iterations)

* `v2_lstm_both_rel`: the LSTM planned since the start (Step 6c), on the frozen inputs as
  30-minute sequences per series. Its settings are fixed in the config before it runs.
* Block-length sensitivity: the paired verdicts recomputed with 6-hour and 3-day blocks
  (`05_report.py --block-minutes 360 / 4320`), main target and buyer-side target.

## LSTM and block-length check (4 Dec, docs/results/report*, docs/results/robust/bid_side/report_block*)

* **LSTM** (frozen inputs, 30-minute per-series sequences): all rows 0.080 (3.5×), better than
  depth_vs_threshold, unclear vs clock, far below XGBoost (0.150). Unscheduled 0.038 (2.4×):
  **worse** than the state rule (-0.009 [-0.012, -0.005]). A sequence model adds nothing over the
  "state vs normal" inputs: consistent with the state-first reading.
* **Block length:** every verdict (main target and buyer-side target, all models) is identical with
  6-hour, 1-day and 3-day blocks; only the interval widths change slightly. The buyer-side win holds
  under all three (e.g. XGB +0.013 [+0.007, +0.020] with 3-day blocks).

## External code review (4 Dec) and what changed

An outside review of the code raised six points. Checked against the code:

| Point | Verdict | Effect on published numbers |
|---|---|---|
| LSTM grid index used floor division | fixed (rounding) | none: bar times are exact minutes |
| depth-change inputs assumed 1 row = 1 minute | fixed (shift in bars) | none for 1-minute bars (all runs); tests with 10 s bars would have had empty columns |
| HMM warning cut chosen on in-sample filtered scores | **fixed** (4 Dec, during the full rerun) | Each series' HMM is now fitted on its last 60 training days minus the final 15; the cut is chosen on those 15 unseen days, like the models' validation month. A fairer competitor, not a change to our models. Takes effect in `rerun_frozen.sh`. |
| report used hard-coded 0 min / 60 s | fixed (reads the config) | none (the config has the same values) |
| metrics.json skipped when results are on GCS | fixed | none (results are local) |
| false alarms per day divided by calendar days, not evaluated minutes | **fixed** | false alarms per day were ~5–10% too low on unscheduled rows (and slightly low where gaps exist); recomputed in the next report run |

Also: the event-matching code now has one implementation (the fast one; the slow one is kept only
as a test reference), and a per-row Python callback in the report was replaced.

## Bug fix in the target (4 Dec, found in the crash case study)

After the 10 Oct 2025 crash the stress line of Bybit SOL fell to **0** for 9,960 minutes
(11–17 Oct 2025, 1.3% of that series; no other series affected): more than 1% of the past week had an
empty book within 2 bps, so "depth below the line" was impossible and those minutes were labelled
calm. Fix: a minute whose stress line is 0 is **unknown** (no target), like a data gap. Everything
downstream is rebuilt with the frozen settings (`pipeline/rerun_frozen.sh`); the old numbers above
are kept for the record, and the changes are reported next to them. OKX remains locked.

## Money simulation: implementation notes (4 Dec 2026, before any run)

Code: `src/maic/money_sim.py`, `pipeline/09_money_sim.py`, tests `tests/test_money_sim.py`. Choices the
design left open, fixed here before the first run:

* **Order sizes** are taken from the months before the first test month (Jul–Sep 2025), one fixed USDT
  size per series for the whole test (the design's "training months only").
* **Warnings follow the same 2-minute hold rule as the reports.** A slice reads the latest finished
  minute at or before its second (no look-ahead).
* **Random warnings (placebo)** = XGBoost's own warning sequence shifted by a random offset per series
  and month: same share of time and same spell lengths, no link to the book.
* **Perfect foresight** has no hold rule (it is an upper bound).
* **Every policy is compared on the same orders:** an order is used only if the book is valid at all
  6 slices and every quantity any policy could need (one slice, or everything left) fits in the known
  book. Orders dropped for each reason are counted in `fit.csv`.
* Bootstrap: 500 draws of whole days (orders grouped by arrival day).

## Money simulation round 1 result, and round 2 protocol (5 Dec 2026, BEFORE round 2 runs)

**Round 1 (frozen design, reported as is):** reacting to a warning by trading everything left at
once costs more than plain TWAP for every policy, **including perfect foresight** (unscheduled orders
that met an event, 50% size: −0.97 bps). One block up to 6× a slice walks far deeper into the book
than the thinning it avoids (depth only falls to ~0.6×). XGBoost "beats" the state rule (+0.28 bps)
only because it reacts less often (11% vs 56% of event orders): less harm, not a saving. Bybit
BTC/ETH: most orders do not fit in the known book (`fit.csv`).

**Round 2 is EXPLORATORY** (decided after seeing round 1) and is reported next to round 1, never
instead of it. Code: `src/maic/money_sim.py` (round 2 section), `pipeline/09b_money_reactions.py`.

* **Book refill rule:** our own fills use up the book and it refills with time constant τ
  (main 1 min; also 0 = round 1's instant refill, and 5 min). Without it, trading faster would be
  free in the model, which would be cheating.
* **Four reactions:** dump (round 1), speed (remaining slices one per minute, same size),
  bump2 (two slices' worth at each warned slot), pause (skip warned slots; anything left at 60 min
  is traded then).
* **Stage 1, oracle only:** TWAP vs perfect foresight, all reactions, plus the prize (extra TWAP cost
  for orders that meet an event). **One rule picks the reaction:** largest perfect-foresight saving,
  unscheduled orders that met an event, 50% size, τ = 1 min, 95% interval above zero. If none
  qualifies, we stop and the paper argues risk value, not cost saving. The oracle carries no model
  information, so this choice cannot tune the models.
* **Stage 2, once:** frozen models, baselines, placebo and oracle with the chosen reaction.
  Any override of the choice is logged here with the reason.

### Round 2 stage 1 result (5 Dec 2026): no reaction pays; stopped by the pre-set rule

* **The prize is small.** Unscheduled orders, refill 1 min: a plain TWAP order that meets a stress
  event pays 0.62 bps vs 0.50 bps otherwise at 50% size (+0.12 bps, about 25% more, i.e. ~12 USDT per
  1m traded). At 25% / 100% size the extra is +0.07 / +0.18 bps. Only ~1.2% of orders meet an event.
* **Even perfect foresight cannot capture it** (event orders, 50%, refill 1 min): pause −0.03 bps,
  bump2 −0.18, speed −0.21, dump −0.97; every interval below zero. Speed only "wins" (+0.03) when
  refill is instant (τ = 0), i.e. when fast trading is free, which is not realistic.
* **Stage 2 was not run**, as the protocol required. Conclusion for the paper: the warnings are
  statistically real, but for slicing a small-to-mid order the cost at stake is about a tenth of a bp,
  less than any reaction gives up. Their value is risk information (knowing the book is about to
  thin), not execution-cost savings. Reported with round 1, as an honest negative result.

## OKX lock box: design fixed (5 Dec 2026, before opening)

Design and the reading rules for each development claim: `docs/results/LOCKBOX_DESIGN.md`.
Main run = transfer (train Binance + Bybit, score OKX, April–November 2026); also pooled training and
the bid-side target. Code: `train_venues` / `test_venues` in the config (a test on a locked venue
refuses to run unless `unlock_holdout` is set), configs in `configs/lockbox/`, and
`pipeline/11_lockbox.sh`, which runs once, records the opening time and commit, and refuses a second run.
Not opened yet; the explanations (#13) come first so nothing is chosen after seeing OKX.

## OKX lock box opened (5 Dec 2026, 17:21 UTC) — results in `docs/results/lockbox/RESULTS.md`

Run once by `pipeline/11_lockbox.sh`; HEAD at opening was 469a411 (same code as the design commit
4a43648; only the explanation results were added in between). Against the pre-set rules: claim 1
holds (XGBoost beats the clock), claim 2 comes out stronger (XGBoost beats the state rule off-schedule,
+0.014 [+0.003, +0.023]), claim 3 holds (bid-side models beat the state rule), claim 4 holds at 2% and
5% budgets but not at 1%. Transfer and pooled training agree. Nothing changed after opening.

## Part B design fixed (6 Dec 2026, before any Part B result)

`docs/results/PARTB_DESIGN.md`: two trade-based stand-ins (Amihud ratio, sweep cost), chosen by
pooled F1 of event matching against the real depth events on Binance Jul–Dec 2025; then a
quarterly walk-forward 2021–2025 with the frozen recipes on trade + clock + relative-trade inputs,
and the Terra (7–13 May 2022) and FTX (6–12 Nov 2022) windows. Code: `src/maic/partb.py`,
`pipeline/12_partb_bars.py`, `pipeline/13_partb_proxy_check.py`. Also: the state-rule baseline now
follows the target's direction (stress = above the line for "above" targets); no change for the
depth targets used so far.

### Part B step 1 result (6 Dec 2026): neither trade-based stand-in reproduces the depth events

Selection bug fixed first: zero matches gave F1 = NaN, which sorted above sweep's 0.031 and picked
Amihud; the rerun picks **sweep_bps_per_m**, as the rule intends. But the match is very weak: 16 of
554 real depth events found within ±5 min (F1 0.031); Amihud 0 of 554.

Diagnostic (`docs/results/partb/diagnose.md`) rules out a timing bug: the archive's and the provider's
1-minute closes are identical at shift 0 (median difference 0.000 bps, all three coins), and sweep's
few matches peak at ±1 minute. The weak match is real:

* Around real depth events the **Amihud ratio falls** to about 0.5× its daily median at the start:
  depth events come with a surge of trading, so price moved per USDT goes down, not up.
* **Sweep cost rises only modestly** after the start (about 1.15–1.37×), far from its own 99th
  percentile; around sweep events real depth is only about 0.9× normal.

So in these liquid pairs, depth stress is a flow event (books empty while volume surges), and
neither price-impact measure from trades marks the same minutes. Part B as designed cannot test the
depth claims; what to do next is a creative-lead decision (not yet taken).

### Part B round 2 protocol (6 Dec 2026, EXPLORATORY, fixed before running it)

Creative-lead decision: try a new stand-in built on what round 1 showed (depth events come with a
trading surge). Candidates, per minute, higher = more surge: trades per minute, USDT traded, and
one-sided aggressive USDT |buy − sell| (`add_surge_candidates`). Same event rules (99th percentile of
the past week, ≥ 2 min, 60-min cooldown) and the same selection rule (best pooled F1 at ±5 min,
Binance Jul–Dec 2025). **New minimum: F1 ≥ 0.25, otherwise Part B stops and only the round-1 finding is
reported.** Labelled exploratory in the paper; the 2025 test quarters share months with the selection
window, the 2022 crash windows do not. Run: `13_partb_proxy_check.py --round 2`.

### Part B round 2 result and run setup (6 Dec 2026)

Round 2 passes the minimum: **trades per minute**, pooled F1 0.349 at ±5 min (finds 226 of 554 real
depth events, 31% of its events are real ones); USDT per minute 0.322; one-sided USDT 0.190
(`docs/results/partb/proxy_check_r2.md`). Frozen as Part B's target, reported as exploratory.
Run: `pipeline/15_partb_run.sh` (labels, baselines, frozen XGBoost/logistic on trade + clock + relative
trade inputs, 18 quarterly folds Jul 2021 – Dec 2025, report, Terra and FTX case studies);
configs `configs/partb/`. `08_case_study.py` generalised (runs, measure and labels as options; folds
found by latest test start, so quarterly folds work); default behaviour unchanged.

### Part B results (6 Dec 2026): `docs/results/partb/RESULTS.md`

XGBoost beats the clock and the state rule pooled over 2021–2025, all rows and off-schedule
(+0.022 and +0.007 vs the state rule); logistic ties the clock on all rows. At 5% budget and in the
Terra and FTX crash weeks the state rule catches the most events and XGBoost the fewest (milder than
10 Oct 2025). Case-study figure title/legend made configurable (Part B figures said "Binance and Bybit,
test month"; rerun with `--scope`); numbers unaffected.

### Fresh days run (14 Dec 2026, commit b119e4b; design `FRESH_DAYS_DESIGN.md`, fixed 11 Dec)

Run once with `pipeline/18_fresh_days.sh`; results in `docs/results/fresh_days/`. **Code fix after
the run, rule unchanged:** `18b_fresh_clock.py` multiplied polars' 8-bit `dt.hour()` by 60, which
overflows (17 * 60 wraps to a negative number), so every New York time bin was wrong and the first
`clock_1744.md` ("0 starts in 17:40-17:49, busiest bin -1:50") is invalid. Fixed by widening to 32-bit
before the arithmetic; the claim-6 rule (>= 5x the all-day rate and busiest bin) is unchanged, and the
script is re-run on the same events, nothing else re-run.

Claim 6 after the fix (commit 0d1048e): 17 of 147 clean starts in 17:40-17:49 New York (16.7x the
all-day rate), busiest bin 17:40. **Holds.**

### Part B source check (14 Dec 2026; rules in `FRESH_DAYS_DESIGN.md`)

**Code fix after the first run, rule unchanged:** `17b_source_check.py` tested B1's median difference
with `(x or 9) <= 0.05`, so an exact median difference of 0.0 (the best possible result) counted as a
failure; every series showed "partly" for that reason alone. Fixed to treat only a missing value as a
failure; thresholds unchanged, nothing else re-run.

**B4 set-up, decided 15 Dec 2026 before B4 was run** (B1–B3 already seen; the B4 rule is
unchanged). The design names the frozen XGBoost model and its cut but not two practical points,
fixed here: (1) Part A stores no fitted model, so `pipeline/17c_b4_scores.py` refits it along
the exact path of `04_train.py` and stops unless the refit reproduces Part A's stored test
scores exactly; (2) the model's relative inputs compare each value with its own past week and
our capture only starts on 7 Dec, so for our source each series is CryptoHFTData's history up
to 8 Dec 00:00 UTC followed by our minutes, as a live run would be; labels and stress line are
CryptoHFTData's for both (as in B3). Binance and Bybit use the development model, OKX the
transfer model, as in Part A.

### Wording corrections before the SSRN revision (17 Dec 2026; nothing re-run, no result changes)

Found while checking the paper against the stored results: (1) OKX was scored on seven months, May–November
2026, not eight (April has no usable minutes; `docs/DATA_REPORT.md` section 13); (2) 21% of events start
between 17:00 and 18:00 New York, 13% in 17:40–17:49 and 5% at exactly 17:44, so "a fifth cluster at 17:44"
was too strong; (3) XGBoost does not use library defaults but the settings in `src/maic/models.py` (300 trees,
depth 6, learning rate 0.05, class-balance weight), the same in every experiment; (4) each model was trained
with one seed (42), now stated; (5) false alarms and warning precision, already in `docs/results/report/`,
are now reported in the paper.
