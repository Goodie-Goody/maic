# Case study: partb_terra_2022 (07 May 2022 00:00 to 14 May 2022 00:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning in the 30 min before).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 07 May 21:23 | 2 | True |  | 10 | 10 |
| binance.BTCUSDT | 08 May 13:56 | 2 | True |  |  |  |
| binance.BTCUSDT | 08 May 17:02 | 2 | True |  | 1 |  |
| binance.BTCUSDT | 09 May 02:29 | 2 | True | 24 | 19 | 24 |
| binance.BTCUSDT | 09 May 13:32 | 2 | True | 30 | 30 | 10 |
| binance.BTCUSDT | 09 May 16:43 | 2 | True | 30 | 30 | 29 |
| binance.BTCUSDT | 09 May 18:22 | 3 | True | 30 | 30 | 29 |
| binance.BTCUSDT | 10 May 00:11 | 2 | True | 30 | 30 | 30 |
| binance.BTCUSDT | 11 May 05:12 | 2 | True | 24 |  | 24 |
| binance.BTCUSDT | 11 May 12:31 | 4 | True | 12 | 30 | 30 |
| binance.BTCUSDT | 11 May 20:54 | 5 | True | 30 |  | 19 |
| binance.BTCUSDT | 12 May 04:23 | 5 | True | 26 | 11 | 26 |
| binance.BTCUSDT | 12 May 07:17 | 4 | True |  | 29 | 30 |
| binance.ETHUSDT | 07 May 22:00 | 2 | True |  | 29 | 30 |
| binance.ETHUSDT | 08 May 02:55 | 2 | True | 24 | 30 | 30 |
| binance.ETHUSDT | 08 May 17:02 | 2 | True |  |  |  |
| binance.ETHUSDT | 08 May 18:35 | 2 | True | 30 | 30 | 13 |
| binance.ETHUSDT | 09 May 02:29 | 2 | True | 24 | 24 | 24 |
| binance.ETHUSDT | 09 May 10:35 | 2 | True | 6 | 11 | 11 |
| binance.ETHUSDT | 09 May 13:32 | 2 | True | 30 | 30 | 24 |
| binance.ETHUSDT | 09 May 15:31 | 3 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 09 May 16:44 | 3 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 10 May 00:11 | 2 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 11 May 05:12 | 2 | True | 24 |  | 24 |
| binance.ETHUSDT | 11 May 09:33 | 2 | True | 27 | 30 | 29 |
| binance.ETHUSDT | 11 May 12:31 | 6 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 11 May 20:55 | 3 | True | 24 | 30 | 30 |
| binance.ETHUSDT | 12 May 04:23 | 4 | True | 30 | 28 | 30 |
| binance.ETHUSDT | 12 May 06:44 | 2 | True |  | 30 | 30 |
| binance.SOLUSDT | 07 May 22:00 | 2 | True |  |  | 28 |
| binance.SOLUSDT | 08 May 02:55 | 2 | True |  |  | 29 |
| binance.SOLUSDT | 08 May 17:07 | 3 | True | 4 | 5 | 5 |
| binance.SOLUSDT | 09 May 10:44 | 2 | True | 20 | 20 | 20 |
| binance.SOLUSDT | 09 May 13:32 | 3 | True | 30 | 30 | 19 |
| binance.SOLUSDT | 09 May 15:32 | 2 | True | 1 | 30 | 28 |
| binance.SOLUSDT | 09 May 16:43 | 4 | True | 29 | 30 | 29 |
| binance.SOLUSDT | 09 May 18:22 | 2 | True | 30 | 30 | 29 |
| binance.SOLUSDT | 09 May 23:58 | 2 | True | 30 | 30 | 30 |
| binance.SOLUSDT | 10 May 05:08 | 2 | True | 30 | 30 | 30 |
| binance.SOLUSDT | 10 May 13:35 | 2 | True | 30 | 30 | 30 |
| binance.SOLUSDT | 11 May 05:12 | 2 | True | 2 | 27 | 29 |
| binance.SOLUSDT | 11 May 12:31 | 62 | True | 30 | 30 | 30 |
| binance.SOLUSDT | 12 May 02:46 | 3 | True | 30 | 29 | 29 |
| binance.SOLUSDT | 12 May 05:16 | 5 | True | 29 | 28 | 29 |
| binance.SOLUSDT | 12 May 06:32 | 2 | True |  | 30 | 30 |

Events: 45; warned in time: XGBoost 35, Logistic 38, State rule 42

