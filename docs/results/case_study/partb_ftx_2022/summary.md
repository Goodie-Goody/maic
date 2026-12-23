# Case study: partb_ftx_2022 (06 Nov 2022 00:00 to 13 Nov 2022 00:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning that had held for 2 minutes
at any point in the 30 min before; it may have begun earlier;
n/a = the event starts too early in this window to tell; not counted).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 08 Nov 03:01 | 3 | True |  | 7 | 10 |
| binance.BTCUSDT | 08 Nov 14:37 | 2 | True | 23 | 30 | 30 |
| binance.BTCUSDT | 08 Nov 16:04 | 14 | True | 30 | 30 | 30 |
| binance.BTCUSDT | 09 Nov 12:49 | 2 | True | 30 |  | 30 |
| binance.BTCUSDT | 09 Nov 15:37 | 3 | True | 3 | 2 | 30 |
| binance.BTCUSDT | 10 Nov 13:31 | 7 | True |  |  | 13 |
| binance.BTCUSDT | 10 Nov 17:39 | 2 | True |  |  | 10 |
| binance.BTCUSDT | 10 Nov 20:55 | 3 | True |  |  |  |
| binance.BTCUSDT | 11 Nov 14:20 | 2 | True | 14 |  | 18 |
| binance.ETHUSDT | 07 Nov 07:53 | 2 | True | 8 | 30 |  |
| binance.ETHUSDT | 07 Nov 22:23 | 6 | True | 17 | 30 | 17 |
| binance.ETHUSDT | 08 Nov 03:01 | 3 | True | 9 | 10 | 9 |
| binance.ETHUSDT | 08 Nov 14:44 | 10 | True | 30 | 30 | 12 |
| binance.ETHUSDT | 08 Nov 16:04 | 14 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 09 Nov 10:11 | 2 | True | 30 | 30 | 30 |
| binance.ETHUSDT | 09 Nov 15:37 | 3 | True | 17 | 30 | 3 |
| binance.ETHUSDT | 09 Nov 23:06 | 3 | True |  | 29 |  |
| binance.ETHUSDT | 10 Nov 12:16 | 2 | True | 19 | 17 | 11 |
| binance.ETHUSDT | 10 Nov 13:31 | 8 | True | 27 | 29 | 3 |
| binance.ETHUSDT | 10 Nov 17:38 | 3 | True | 30 | 30 | 3 |
| binance.ETHUSDT | 11 Nov 14:22 | 5 | True | 23 | 23 | 19 |
| binance.SOLUSDT | 06 Nov 16:00 | 2 | True | 8 | 9 | 8 |
| binance.SOLUSDT | 07 Nov 07:52 | 4 | True | 24 | 30 | 8 |
| binance.SOLUSDT | 07 Nov 15:49 | 3 | True | 25 | 30 | 1 |
| binance.SOLUSDT | 07 Nov 22:17 | 17 | True |  | 30 | 30 |
| binance.SOLUSDT | 08 Nov 02:55 | 2 | True | 4 | 18 | 4 |
| binance.SOLUSDT | 08 Nov 05:21 | 8 | True |  | 30 | 30 |
| binance.SOLUSDT | 08 Nov 06:45 | 5 | True | 30 | 30 | 25 |
| binance.SOLUSDT | 08 Nov 16:04 | 24 | True | 30 | 30 |  |
| binance.SOLUSDT | 09 Nov 08:02 | 3 | True | 29 | 30 | 19 |
| binance.SOLUSDT | 09 Nov 15:55 | 2 | True | 21 | 30 | 20 |
| binance.SOLUSDT | 09 Nov 18:01 | 3 | True | 3 | 30 | 22 |
| binance.SOLUSDT | 10 Nov 12:12 | 8 | True | 13 | 30 | 7 |
| binance.SOLUSDT | 10 Nov 13:31 | 2 | True | 29 | 30 | 29 |

Events: 34; warned in time: XGBoost 27, Logistic 29, State rule 30

