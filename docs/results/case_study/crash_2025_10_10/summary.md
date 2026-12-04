# Case study: crash_2025_10_10 (10 Oct 2025 18:00 to 11 Oct 2025 06:00 UTC)

Illustration only. Warnings use each run's cut for this test month (chosen on training data).
Cells: minutes of warning before the event started (empty = no warning in the 30 min before).

| series | event start (UTC) | lasted (min) | clean | XGBoost | Logistic | State rule |
|---|---|---|---|---|---|---|
| binance.BTCUSDT | 10 Oct 19:17 | 2 | True | 28 | 30 | 27 |
| binance.BTCUSDT | 10 Oct 20:51 | 24 | True |  | 30 | 6 |
| binance.ETHUSDT | 10 Oct 19:30 | 2 | True | 29 | 30 | 27 |
| binance.SOLUSDT | 10 Oct 19:06 | 3 | True | 27 | 30 | 26 |
| binance.SOLUSDT | 10 Oct 20:51 | 129 | True |  | 30 | 29 |
| bybit.BTCUSDT | 10 Oct 19:22 | 2 | False |  |  |  |
| bybit.BTCUSDT | 10 Oct 20:51 | 129 | True |  | 17 | 30 |
| bybit.BTCUSDT | 11 Oct 03:29 | 3 | True |  | 5 | 5 |
| bybit.ETHUSDT | 10 Oct 19:11 | 2 | True | 22 | 30 | 30 |
| bybit.ETHUSDT | 10 Oct 20:51 | 129 | True |  | 29 | 29 |
| bybit.SOLUSDT | 10 Oct 19:30 | 2 | True | 15 | 29 | 29 |
| bybit.SOLUSDT | 10 Oct 20:51 | 129 | True |  | 30 | 20 |

Events: 12; warned in time: XGBoost 5, Logistic 11, State rule 11

