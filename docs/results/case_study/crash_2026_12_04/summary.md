# Case study: crash_2026_12_04 (04 Dec 2026 18:00 to 05 Dec 2026 06:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning that had held for 2 minutes
at any point in the 30 min before; it may have begun earlier;
n/a = the event starts too early in this window to tell; not counted).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 04 Dec 18:01 | 7 | True | n/a | n/a | n/a |
| binance.BTCUSDT | 04 Dec 20:30 | 8 | True | 26 | 30 | 25 |
| binance.BTCUSDT | 04 Dec 22:41 | 19 | True | 23 | 30 |  |
| binance.BTCUSDT | 05 Dec 02:11 | 2 | True |  | 23 |  |
| binance.ETHUSDT | 04 Dec 18:01 | 5 | True | n/a | n/a | n/a |
| binance.ETHUSDT | 04 Dec 21:56 | 2 | True | 25 | 30 |  |
| binance.SOLUSDT | 04 Dec 22:44 | 22 | True | 30 | 25 |  |
| bybit.BTCUSDT | 04 Dec 18:02 | 4 | True | n/a | n/a | n/a |
| bybit.BTCUSDT | 04 Dec 20:33 | 2 | True | 2 | 30 | 2 |
| bybit.BTCUSDT | 04 Dec 22:40 | 22 | True | 21 | 30 | 30 |
| bybit.ETHUSDT | 04 Dec 18:02 | 2 | True | n/a | n/a | n/a |
| bybit.ETHUSDT | 04 Dec 22:41 | 21 | True | 24 | 23 |  |
| bybit.SOLUSDT | 04 Dec 22:44 | 18 | True | 30 | 18 |  |
| bybit.SOLUSDT | 05 Dec 02:12 | 2 | True |  | 16 |  |

Events: 10; warned in time: XGBoost 8, Logistic 10, State rule 3

