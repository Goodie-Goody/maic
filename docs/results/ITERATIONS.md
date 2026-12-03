# Model iterations (every attempt is recorded here, kept or not)

Development data: Binance + Bybit, 14 monthly walk-forward folds (Oct 2025 – Nov 2026).
OKX stays locked until the final run; it is the clean test of whatever is chosen here.

| # | Date | Runs | Change | Result (pooled PR-AUC lift; all rows / unscheduled) | Decision |
|---|---|---|---|---|---|
| 0 | 3 Dec | `v2_baselines` | 9 baselines | best: clock 3.8× / depth_vs_threshold 3.0× | the bar to beat |
| 1 | 3 Dec | `v2_{logreg,xgboost}_{trade,book,both}` | raw trade / book inputs + NY clock | best all rows XGB trade 4.9×; best unscheduled logreg trade 2.2×; **no model beats depth_vs_threshold on unscheduled rows**; book inputs weaker than trade inputs | inputs are raw dollars, so the "state vs normal" signal is missing → iteration 2 |
| 2 | 3 Dec | `v2_*_rel` | + relative inputs: log(X / own past-7-day normal) for depth 1/2/5 bps, spread, RV, intensity, volume, ILLIQ; depth vs its stress line; depth change 5 / 15 min | (running) | |
