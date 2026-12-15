# Case study: crash_2026_12_04 (04 Dec 2026 18:00 to 05 Dec 2026 06:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning in the 30 min before).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 04 Dec 18:01 | 7 | True |  |  |  |
| binance.BTCUSDT | 04 Dec 20:30 | 8 | True | 27 | 30 | 26 |
| binance.BTCUSDT | 04 Dec 22:41 | 19 | True | 24 | 30 | 10 |
| binance.BTCUSDT | 05 Dec 02:11 | 2 | True |  | 26 | 24 |
| binance.ETHUSDT | 04 Dec 18:01 | 5 | True |  |  |  |
| binance.ETHUSDT | 04 Dec 21:56 | 2 | True | 28 | 30 | 26 |
| binance.SOLUSDT | 04 Dec 22:44 | 22 | True | 30 | 26 | 3 |
| bybit.BTCUSDT | 04 Dec 18:02 | 4 | True | 1 | 1 | 1 |
| bybit.BTCUSDT | 04 Dec 20:33 | 2 | True | 29 | 30 | 29 |
| bybit.BTCUSDT | 04 Dec 22:40 | 22 | True | 24 | 30 | 30 |
| bybit.ETHUSDT | 04 Dec 18:02 | 2 | True | 1 | 1 | 1 |
| bybit.ETHUSDT | 04 Dec 22:41 | 21 | True | 29 | 24 | 23 |
| bybit.SOLUSDT | 04 Dec 22:44 | 18 | True | 30 | 26 |  |
| bybit.SOLUSDT | 05 Dec 02:12 | 2 | True |  | 29 |  |

Events: 14; warned in time: XGBoost 10, Logistic 12, State rule 10

