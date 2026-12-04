# Model iterations (every attempt is recorded here, kept or not)

Development data: Binance + Bybit, 14 monthly walk-forward folds (Oct 2025 – Nov 2026).
OKX stays locked until the final run; it is the clean test of whatever is chosen here.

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
