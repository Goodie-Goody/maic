# Fresh days and second data source: design (fixed 11 Dec 2026, BEFORE any result)

Every model, cut and setting in v2 was frozen on 4 Dec 2026 (ITERATIONS.md, "Freeze") and the OKX
lock box has been opened once. This page fixes, before anyone sees a number, two more tests:

* **A. Fresh days.** The frozen setup scored on days that did not exist when it was frozen.
* **B. Second source.** The same minutes rebuilt from our own capture (crypto-lob-stream) instead
  of CryptoHFTData, to see whether the inputs, the events and the warnings agree.

Plus one exploratory look (C) that has no pass/fail rule.

**What has been looked at so far:** collector health only (file counts, silences, sequence gaps,
restarts) for 7–11 Dec, and one check on 8 Dec that CryptoHFTData files for 5 Dec exist. No depth
values, labels, events, features or model outputs from December 2026 have been computed or seen.

Anything changed after a result is seen is logged in ITERATIONS.md as a change made after seeing
these results, with the reason.

## A. Fresh days (CryptoHFTData, frozen setup)

**Window:** 1 Dec 2026 00:00 to 14 Dec 2026 00:00 UTC (13 days). No daylight-saving change falls
inside it.

**Data:** downloaded with `pipeline/01_download.py` and checked with `01b_quality_report.py`
exactly as before; same usable-month, book-validity and unknown-minute rules. Days the provider
lacks are unknown minutes, not filled.

**Runs:** one extra fold, `["2025-07-01", "2026-12-01", "2026-12-01", "2026-12-14"]`, added to the
fold list and nothing else changed:

| Run | Trains on | Scores | Configs |
|---|---|---|---|
| A1. Development venues | Binance + Bybit, Jul 2025 – Nov 2026 | Binance + Bybit, 1–13 Dec | `v2_xgboost_both_rel`, `v2_logreg_both_rel`, `v2_baselines` |
| A2. Held-out venue | Binance + Bybit only (lock-box run A recipe) | OKX, 1–13 Dec | `lockbox/transfer_*` |

Warning cuts are chosen exactly as before (models: last 30 training days; baselines: training
data). No December data touches any fitted number.

**Expected size:** about one clean event per series per day, so roughly 75–120 events over the nine
series. Intervals will be wide, and that will be stated, not explained away.

**How results are read.** Same report as the main study (`pipeline/05_report.py`): PR-AUC with
1-day block bootstrap, paired differences on the same rows and days, same-alarm-budget event
recall, on all rows and unscheduled rows. Each claim is reported as **holds / weaker / reversed**
with its interval, whatever the outcome.

| Claim from the paper | Holds on fresh days if |
|---|---|
| 1. XGBoost beats the clock on all rows | A1: paired XGBoost − clock PR-AUC interval above zero |
| 2. XGBoost beats the depth-versus-threshold rule on all rows | A1: paired XGBoost − depth rule interval above zero |
| 3. Off-schedule, models are not clearly better than the state rule | A1: XGBoost − state rule interval includes zero (above zero is reported as stronger) |
| 4. At equal alarm budget the state rule catches more events | A1: same-budget recall, state rule ≥ XGBoost at 1/2/5% |
| 5. The result carries to the held-out venue | A2: paired XGBoost − clock interval above zero on OKX |
| 6. The 17:44 New York cluster persists | pooled over nine series: event-start rate in 17:40–17:49 New York ≥ 5× the all-day rate, and 17:40–17:49 is the busiest 10-minute bin of the day |

"Weaker" means the point estimate has the paper's sign but the interval includes zero;
"reversed" means the interval is entirely on the other side.

## B. Second source (crypto-lob-stream vs CryptoHFTData, same minutes)

**Window:** 8 Dec 2026 00:00 to 14 Dec 2026 00:00 UTC (6 full days). 7 Dec is left out because
our capture only started at 13:00 that day.

**Series:** the nine spot series (Binance, Bybit, OKX × BTC, ETH, SOL USDT), captured by the GCP
collector (`lob-streamer-v2`, crypto-lob-stream 0.9.3) into `gs://crypto-lob-stream-2026-v2`.

**Known incidents in our capture, fixed now:** collector restarts on 7 Dec ~14:16 and
8 Dec ~19:48 UTC (each under 3 s), and a collector-side stall on 8 Dec 14:47–15:07 UTC affecting
all exchanges. These minutes stay in; the existing book-validity rule (valid ≥ 90% of the minute)
decides whether each minute is known, as it does for CryptoHFTData.

**How the second source is built:** our depth and trade messages go through the same book rebuild
(`maic.features.book`, self-healing after a lost message) and the same feature code as
CryptoHFTData. The only new code is a reader that maps crypto-lob-stream files to the input format
the rebuild already takes. Because our capture has no 7-day history before 8 Dec, **both sources
use CryptoHFTData's stress line L_t**; only the depth D_t and the features differ.

| Comparison (per series, minutes known in both sources) | Agrees if |
|---|---|
| B1. 2-bp depth D_t per minute | Spearman ≥ 0.95 and median absolute relative difference ≤ 5% |
| B2. Trade count per minute | Spearman ≥ 0.99 |
| B3. Stress events (with the common L_t) | ≥ 90% of CryptoHFTData events have a matching start within ±2 min in our source, and ≥ 90% the other way |
| B4. Frozen XGBoost warning scores | Spearman ≥ 0.90; warnings at the frozen cut agree on ≥ 95% of minutes |

Each series is reported as **agrees / partly / disagrees**: "partly" means at least one but not all
of B1–B4 pass. The share of minutes known in one source but not the other is reported both ways,
with the incidents above marked.

**Why these thresholds:** both sources record the same public exchange messages, so a faithful
capture should reproduce depth almost exactly; small differences are expected from message timing
and book-rebuild boundaries. B4 is looser because the model compounds small input differences.

**What it means:** if every series agrees, crypto-lob-stream can stand in for the provider as a
live input, which is what a later real-time (shadow) run of the frozen model would need. If not,
we report where and by how much, and do not tune anything to make them agree.

## C. What happens at 17:44 New York (exploratory, no pass/fail)

The paper suggests the 17:44 cluster comes from an automated daily process at a large liquidity
provider. With our full message capture (8–13 Dec), for each day and series, around 17:35–17:55
New York: split each fall in 2-bp depth into depth removed by trades and depth removed without
trades (cancellations), by side. A process that withdraws quotes would show mostly cancellations,
on both sides, starting at the same second across venues. This is reported descriptively, labelled
exploratory, and makes no claim beyond what it shows.

## Order of work

1. Commit this page (the commit time is the timestamp of these rules).
2. Download and quality-check CryptoHFTData for 1–13 Dec; build features and labels.
3. Run A1 and A2 once; write the results under `docs/results/fresh_days/`.
4. Build the crypto-lob-stream reader; run B; write `docs/results/source_check/`.
5. Run C; write `docs/results/clock_1744/`.
