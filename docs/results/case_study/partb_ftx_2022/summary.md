# Case study: partb_ftx_2022 (06 Nov 2022 00:00 to 13 Nov 2022 00:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning in the 30 min before).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 08 Nov 03:01 | 3 | True | 10 | 8 | 11 |
| binance.BTCUSDT | 08 Nov 14:37 | 2 | True | 24 | 30 | 30 |
| binance.BTCUSDT | 08 Nov 16:04 | 14 | True | 30 | 30 | 30 |
| binance.BTCUSDT | 09 Nov 12:49 | 2 | True | 30 | 25 | 30 |
| binance.BTCUSDT | 09 Nov 15:37 | 3 | True | 4 | 3 | 30 |
| binance.BTCUSDT | 10 Nov 13:31 | 7 | True |  |  | 28 |
| binance.BTCUSDT | 10 Nov 17:39 | 2 | True | 3 | 1 | 22 |
| binance.BTCUSDT | 10 Nov 20:55 | 3 | True |  |  | 1 |
| binance.BTCUSDT | 11 Nov 14:20 | 2 | True | 15 | 4 | 22 |
| binance.ETHUSDT | 07 Nov 07:53 | 2 | True | 9 | 30 | 8 |
| binance.ETHUSDT | 07 Nov 22:23 | 6 | True | 20 | 30 | 18 |
| binance.ETHUSDT | 08 Nov 03:01 | 3 | True | 10 | 11 | 10 |
| binance.ETHUSDT | 08 Nov 14:44 | 10 | True | 30 | 30 | 25 |
| binance.ETHUSDT | 08 Nov 16:04 | 14 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 09 Nov 10:11 | 2 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 09 Nov 15:37 | 3 | True | 18 | 30 | 27 |
| binance.ETHUSDT | 09 Nov 23:06 | 3 | True |  | 30 | 18 |
| binance.ETHUSDT | 10 Nov 12:16 | 2 | True | 20 | 18 | 12 |
| binance.ETHUSDT | 10 Nov 13:31 | 8 | True | 30 | 30 | 24 |
| binance.ETHUSDT | 10 Nov 17:38 | 3 | True | 30 | 30 | 6 |
| binance.ETHUSDT | 11 Nov 14:22 | 5 | True | 24 | 24 | 20 |
| binance.SOLUSDT | 06 Nov 16:00 | 2 | True | 9 | 28 | 9 |
| binance.SOLUSDT | 07 Nov 07:52 | 4 | True | 27 | 30 | 25 |
| binance.SOLUSDT | 07 Nov 15:49 | 3 | True | 28 | 30 | 2 |
| binance.SOLUSDT | 07 Nov 22:17 | 17 | True | 18 | 30 | 30 |
| binance.SOLUSDT | 08 Nov 02:55 | 2 | True | 5 | 27 | 5 |
| binance.SOLUSDT | 08 Nov 05:21 | 8 | True |  | 30 | 30 |
| binance.SOLUSDT | 08 Nov 06:45 | 5 | True | 30 | 30 | 26 |
| binance.SOLUSDT | 08 Nov 16:04 | 24 | True | 30 | 30 | 15 |
| binance.SOLUSDT | 09 Nov 08:02 | 3 | True | 30 | 30 | 29 |
| binance.SOLUSDT | 09 Nov 15:55 | 2 | True | 28 | 30 | 21 |
| binance.SOLUSDT | 09 Nov 18:01 | 3 | True | 28 | 30 | 28 |
| binance.SOLUSDT | 10 Nov 12:12 | 8 | True | 30 | 30 | 26 |
| binance.SOLUSDT | 10 Nov 13:31 | 2 | True | 30 | 30 | 30 |

Events: 34; warned in time: XGBoost 30, Logistic 32, State rule 34

