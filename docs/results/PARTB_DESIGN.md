# Part B: five years of Binance trades (2021–2025), design fixed 6 Dec 2026 before any result

Decided by the creative lead on 6 Dec 2026: test two trade-based stand-ins and keep the better one;
then a five-year walk-forward plus a focused look at the Terra and FTX crashes. Changes after this
date are logged in ITERATIONS.md as made after seeing results.

## Why a stand-in

The archive (data report §9b: 10.16 billion trades, checksum-verified) has **trades only**. The main
target is order-book depth within 2 bps, which trades cannot show directly. A thin book has a
fingerprint in trades: **the same buying or selling moves the price further.**

## Step 1: choose the stand-in on the overlap (`pipeline/13_partb_proxy_check.py`)

Candidates, per 1-minute bar, higher = thinner (`src/maic/partb.py`):

* **amihud_bps_per_m**: |1-minute return| in bps per 1 million USDT traded (Amihud ratio).
* **sweep_bps_per_m**: how far single aggressive orders walk the price, in bps per 1 million USDT of
  aggressive flow (a burst = trades with the same timestamp and aggressor side).

Each becomes stress events with the **same rules as the main target**: past-only 7-day line (here
the 99th percentile, since higher = thinner), at least 2 minutes, 60-minute cooldown, 30-minute
horizon. On **Binance BTC/ETH/SOL, July–December 2025**, where the real depth target also exists,
their event starts are matched with the real depth events' starts.

**Decision rule:** the candidate with the higher pooled F1 at ±5 minutes is frozen. Also reported:
±2 and ±10 minutes, per coin, and the minute-level rank correlation with real 2-bps depth. Whatever
the F1, it is reported as the stand-in's measured validity; there is no minimum to clear, but the
paper states plainly how closely the stand-in tracks real depth.

## Step 2: five-year walk-forward (after Step 1)

* **Data:** Binance BTC/ETH/SOL spot, 1-minute bars, January 2021 – December 2025, built with the
  main study's trade formulas and windows (`pipeline/12_partb_bars.py`).
* **Target:** a stand-in event starts within the next 30 minutes (Step 1's choice).
* **Folds:** expanding window, quarterly test periods: train from January 2021 to the quarter's start,
  test the quarter; first test quarter July–September 2021, last October–December 2025 (18 folds).
  Warning cut chosen on the last 30 days of training; 60-minute embargo.
* **Models:** the frozen recipes (XGBoost and logistic regression, settings unchanged), with the
  inputs that exist without a book: trade features, New York clock, and the relative (vs past week)
  trade features. No order-book inputs.
* **Baselines:** base rate, clock, volatility rule (RV_300s), the state rule (stand-in vs its own
  line), recent events, HMM.
* **Report:** the main study's report (PR-AUC lift with 1-day block bootstrap, paired differences,
  equal-alarm-budget comparison, event metrics), all rows and unscheduled rows.

## Step 3: the two crashes (fixed now, before looking)

* **Terra/LUNA:** 7–13 May 2022. **FTX:** 6–12 November 2022 (both inside the walk-forward test
  quarters, so the models never trained on them).
* For each stand-in event in those windows: did XGBoost, logistic regression and the state rule warn
  in time (the 10 Oct 2025 case-study method, `pipeline/08_case_study.py`)?
* The question carried over from the 10 Oct 2025 case study: **does XGBoost again miss the biggest
  moves** (trees cannot extrapolate beyond training values)? Reported whichever way it comes out.

## What Part B can and cannot claim

It tests whether the early-warning result holds **across five years and two major crashes** on one
venue, for a trade-based version of the target. It does not test order-book depth itself before
June 2025; the Step 1 match measures how close the stand-in is.
