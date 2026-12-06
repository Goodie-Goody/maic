# Part B results: five years of Binance trades, 2021–2025 (EXPLORATORY)

Target: a trading-surge event (trades per minute above its past-week 99th percentile for ≥ 2 min)
starts within 30 minutes. Chosen on the Jul–Dec 2025 overlap after a first round of stand-ins failed;
it finds 41% of real order-book depth events within ±5 min (F1 0.35). Frozen model recipes with
trade-only inputs, 18 quarterly test periods (Jul 2021 – Dec 2025), never trained on a test quarter.
Reports: `report/`, `labels.md`; case studies `docs/results/case_study/partb_terra_2022/`, `partb_ftx_2022/`.

## Pooled over 2021–2025 (paired PR-AUC differences, 1-day block bootstrap)

| Rows | Comparison | Difference [95%] | Verdict |
|---|---|---|---|
| all | XGBoost − clock | +0.017 [+0.013, +0.020] | better |
| all | XGBoost − state rule | +0.022 [+0.019, +0.025] | better |
| all | logistic − clock | −0.004 [−0.009, 0.000] | unclear |
| all | logistic − state rule | +0.001 [−0.001, +0.003] | unclear |
| unscheduled | XGBoost − clock | +0.023 [+0.020, +0.025] | better |
| unscheduled | XGBoost − state rule | +0.007 [+0.005, +0.009] | better |
| unscheduled | logistic − clock | +0.018 [+0.016, +0.021] | better |
| unscheduled | logistic − state rule | +0.003 [+0.001, +0.004] | better |

PR-AUC (all rows): XGBoost 0.088, clock 0.071, state rule 0.066, logistic 0.067; base rate about 0.03.

## Equal alarm budget (event recall; median lead in minutes)

| Rows | Budget | XGBoost | Logistic | State rule |
|---|---|---|---|---|
| all | 1% | 0.19 (14) | 0.10 (10) | 0.14 (7) |
| all | 2% | 0.30 (15) | 0.18 (12) | 0.30 (9.5) |
| all | 5% | 0.48 (17) | 0.38 (14) | 0.54 (13) |
| unscheduled | 1% | 0.20 (10) | 0.09 (11) | 0.14 (7) |
| unscheduled | 2% | 0.30 (12) | 0.18 (11) | 0.30 (9) |
| unscheduled | 5% | 0.48 (15) | 0.37 (13) | 0.52 (12) |

## Crash windows (events warned within the 30 minutes before they started)

| Window | Events | XGBoost | Logistic | State rule |
|---|---|---|---|---|
| Terra, 7–13 May 2022 | 45 | 35 | 38 | 42 |
| FTX, 6–12 Nov 2022 | 34 | 30 | 32 | 34 |

During both crash weeks all three warn often (see the figures), so "warned in time" is easier than in
calm weeks; the order (state rule ≥ logistic ≥ XGBoost) is the point, not the totals.

## Reading

* The development and OKX pattern holds over five years: **XGBoost beats the clock and the state rule**,
  including off-schedule, and warns earlier (median lead 14–17 vs 7–13 min); **logistic regression is
  not better than the clock on all rows** (as on OKX).
* **At wider alarm budgets (5%) the state rule catches more events**, and **in crash weeks the state
  rule warns in time most often, XGBoost least**: the 10 Oct 2025 weakness appears again, milder
  (35/45 and 30/34 here vs 5/12 then).
* Exploratory and on a trade-based stand-in that matches real depth events only partly (F1 0.35): it
  supports the robustness of the ranking over time, not the depth result itself.
