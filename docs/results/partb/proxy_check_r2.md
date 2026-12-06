# Part B: which trade-based stand-in matches the real depth events? (auto-generated)

Binance BTC/ETH/SOL, Jul-Dec 2025, minutes where both the real target and the stand-in can be judged.
Same event rules as the main target (99th percentile, since higher = thinner). Event start times matched
within +-tol minutes. Decision rule fixed beforehand: higher pooled F1 at +-5 minutes.

Round 2 (EXPLORATORY: candidates chosen after round 1); minimum F1 0.25.

## Choice: **trades_per_min**

## Pooled over the three coins

| proxy | tol_min | real_events | proxy_events | real_found | proxy_right | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|
| one_sided_usdt_per_min | 2 | 554 | 614 | 89 | 89 | 0.161 | 0.145 | 0.152 |
| trades_per_min | 2 | 554 | 740 | 200 | 200 | 0.361 | 0.270 | 0.309 |
| usdt_per_min | 2 | 554 | 780 | 189 | 189 | 0.341 | 0.242 | 0.283 |
| one_sided_usdt_per_min | 5 | 554 | 614 | 111 | 111 | 0.200 | 0.181 | 0.190 |
| trades_per_min | 5 | 554 | 740 | 226 | 226 | 0.408 | 0.305 | 0.349 |
| usdt_per_min | 5 | 554 | 780 | 215 | 215 | 0.388 | 0.276 | 0.322 |
| one_sided_usdt_per_min | 10 | 554 | 614 | 125 | 125 | 0.226 | 0.204 | 0.214 |
| trades_per_min | 10 | 554 | 740 | 245 | 245 | 0.442 | 0.331 | 0.379 |
| usdt_per_min | 10 | 554 | 780 | 238 | 238 | 0.430 | 0.305 | 0.357 |

## Per coin (+-5 minutes)

| symbol | proxy | real_events | proxy_events | recall | precision | f1 | real_found | proxy_right |
|---|---|---|---|---|---|---|---|---|
| BTCUSDT | trades_per_min | 196 | 234 | 0.418 | 0.350 | 0.381 | 82 | 82 |
| BTCUSDT | usdt_per_min | 196 | 249 | 0.454 | 0.357 | 0.400 | 89 | 89 |
| BTCUSDT | one_sided_usdt_per_min | 196 | 216 | 0.255 | 0.231 | 0.243 | 50 | 50 |
| ETHUSDT | trades_per_min | 176 | 268 | 0.460 | 0.302 | 0.365 | 81 | 81 |
| ETHUSDT | usdt_per_min | 176 | 272 | 0.415 | 0.268 | 0.326 | 73 | 73 |
| ETHUSDT | one_sided_usdt_per_min | 176 | 209 | 0.205 | 0.172 | 0.187 | 36 | 36 |
| SOLUSDT | trades_per_min | 182 | 238 | 0.346 | 0.265 | 0.300 | 63 | 63 |
| SOLUSDT | usdt_per_min | 182 | 259 | 0.291 | 0.205 | 0.240 | 53 | 53 |
| SOLUSDT | one_sided_usdt_per_min | 182 | 189 | 0.137 | 0.132 | 0.135 | 25 | 25 |

## Minute-level rank correlation with the real 2-bps depth (negative = moves with thinning)

| symbol | proxy | minutes | spearman_vs_depth |
|---|---|---|---|
| BTCUSDT | trades_per_min | 263271 | -0.528 |
| BTCUSDT | usdt_per_min | 263271 | -0.268 |
| BTCUSDT | one_sided_usdt_per_min | 263271 | -0.119 |
| ETHUSDT | trades_per_min | 263297 | -0.472 |
| ETHUSDT | usdt_per_min | 263297 | -0.191 |
| ETHUSDT | one_sided_usdt_per_min | 263297 | -0.088 |
| SOLUSDT | trades_per_min | 263411 | -0.222 |
| SOLUSDT | usdt_per_min | 263411 | -0.057 |
| SOLUSDT | one_sided_usdt_per_min | 263411 | -0.010 |
