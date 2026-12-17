# OKX lock box: results against the rules fixed beforehand

Opened once on 5 Dec 2026, 17:21 UTC (`OPENED.md`; HEAD was 469a411, which differs from the design
commit 4a43648 only by the explanation results, not by code). Design and reading rules:
`docs/results/LOCKBOX_DESIGN.md`. OKX scored May–November 2026 (the design
says April–November; April had no usable minutes, see the note at the end). Full reports: `transfer/report`,
`pooled/report`, `transfer_bid_side/report`.

| Development claim | Rule | OKX result (A, transfer unless stated) | Verdict |
|---|---|---|---|
| 1. Models beat the clock on all rows | XGBoost − clock above zero | +0.058 [+0.044, +0.074] (PR-AUC 0.145) | **holds** (logistic is worse than the clock on all rows: −0.017 [−0.032, −0.006]) |
| 2. Off-schedule, models not clearly better than the state rule | XGBoost − state rule includes zero or above | +0.014 [+0.003, +0.023]; logistic +0.003 [−0.004, +0.008] | **stronger than on development** for XGBoost; logistic as on development |
| 3. Bid-side target: models beat the state rule off-schedule | run C, both intervals above zero | logistic +0.019 [+0.013, +0.025]; XGBoost +0.016 [+0.008, +0.023] | **holds** |
| 4. At equal alarm budget the state rule catches more events | state rule ≥ models at 1/2/5% | off-schedule recall 1%: 0.15 vs XGB 0.22 / logit 0.16; 2%: 0.34 vs 0.33 / 0.26; 5%: 0.56 vs 0.48 / 0.40 | **holds at 2% and 5%, not at 1%** (weaker) |

Pooled training (OKX's own past added, run B) gives almost the same numbers as transfer (XGBoost −
state rule off-schedule +0.016 [+0.005, +0.025]): what was learned on Binance and Bybit carries over
without OKX data. At the 1–2% budgets XGBoost's warnings come earlier (median lead 21–26 min, all rows)
than the state rule's (7–9 min).

**Note, 17 Dec 2026 (wording only, no number changes).** This file and the paper said OKX was scored on
April–November 2026, eight months. It was scored on seven, May–November: April 2026 fails the usable-month
rule (book valid in 70% of seconds, rule 90%; `docs/quality/usable.csv`), so it has no known minutes and no
labels (`docs/labels/monthly.csv`), and the first scored fold is May (`transfer/*/summary.csv`). The rule
removed April automatically when the lock box was opened. `LOCKBOX_DESIGN.md` is the pre-registered text
and is left as written.
