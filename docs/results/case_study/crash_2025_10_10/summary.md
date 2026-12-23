# Case study: crash_2025_10_10 (10 Oct 2025 18:00 to 11 Oct 2025 06:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning that had held for 2 minutes
at any point in the 30 min before; it may have begun earlier;
n/a = the event starts too early in this window to tell; not counted).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 10 Oct 19:17 | 2 | True | 27 | 30 | 7 |
| binance.BTCUSDT | 10 Oct 20:51 | 24 | True |  | 30 |  |
| binance.ETHUSDT | 10 Oct 19:30 | 2 | True | 28 | 30 | 13 |
| binance.SOLUSDT | 10 Oct 19:06 | 3 | True | 26 | 30 | 25 |
| binance.SOLUSDT | 10 Oct 20:51 | 129 | True |  | 30 | 19 |
| bybit.BTCUSDT | 10 Oct 19:22 | 2 | False |  |  |  |
| bybit.BTCUSDT | 10 Oct 20:51 | 129 | True |  |  | 30 |
| bybit.BTCUSDT | 11 Oct 03:29 | 3 | True |  |  |  |
| bybit.ETHUSDT | 10 Oct 19:11 | 2 | True | 21 | 29 | 29 |
| bybit.ETHUSDT | 10 Oct 20:51 | 129 | True |  | 28 |  |
| bybit.SOLUSDT | 10 Oct 19:30 | 2 | True |  | 28 | 28 |
| bybit.SOLUSDT | 10 Oct 20:51 | 129 | True |  | 30 |  |

Events: 12; warned in time: XGBoost 4, Logistic 9, State rule 7

