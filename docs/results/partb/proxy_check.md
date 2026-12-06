# Part B: which trade-based stand-in matches the real depth events? (auto-generated)

Binance BTC/ETH/SOL, Jul-Dec 2025, minutes where both the real target and the stand-in can be judged.
Same event rules as the main target (99th percentile, since higher = thinner). Event start times matched
within +-tol minutes. Decision rule fixed beforehand: higher pooled F1 at +-5 minutes.

## Choice: **sweep_bps_per_m**

## Pooled over the three coins

| proxy | tol_min | real_events | proxy_events | real_found | proxy_right | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|
| amihud_bps_per_m | 2 | 554 | 320 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| sweep_bps_per_m | 2 | 554 | 491 | 8 | 8 | 0.014 | 0.016 | 0.015 |
| amihud_bps_per_m | 5 | 554 | 320 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| sweep_bps_per_m | 5 | 554 | 491 | 16 | 16 | 0.029 | 0.033 | 0.031 |
| amihud_bps_per_m | 10 | 554 | 320 | 1 | 1 | 0.002 | 0.003 | 0.002 |
| sweep_bps_per_m | 10 | 554 | 491 | 23 | 23 | 0.042 | 0.047 | 0.044 |

## Per coin (+-5 minutes)

| symbol | proxy | real_events | proxy_events | recall | precision | f1 | real_found | proxy_right |
|---|---|---|---|---|---|---|---|---|
| BTCUSDT | amihud_bps_per_m | 196 | 94 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| BTCUSDT | sweep_bps_per_m | 196 | 168 | 0.010 | 0.012 | 0.011 | 2 | 2 |
| ETHUSDT | amihud_bps_per_m | 176 | 106 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| ETHUSDT | sweep_bps_per_m | 176 | 149 | 0.023 | 0.027 | 0.025 | 4 | 4 |
| SOLUSDT | amihud_bps_per_m | 182 | 120 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| SOLUSDT | sweep_bps_per_m | 182 | 174 | 0.055 | 0.057 | 0.056 | 10 | 10 |

## Minute-level rank correlation with the real 2-bps depth (negative = moves with thinning)

| symbol | proxy | minutes | spearman_vs_depth |
|---|---|---|---|
| BTCUSDT | amihud_bps_per_m | 263271 | -0.146 |
| BTCUSDT | sweep_bps_per_m | 263271 | -0.485 |
| ETHUSDT | amihud_bps_per_m | 263297 | -0.071 |
| ETHUSDT | sweep_bps_per_m | 263297 | -0.486 |
| SOLUSDT | amihud_bps_per_m | 263411 | -0.103 |
| SOLUSDT | sweep_bps_per_m | 263411 | -0.294 |
