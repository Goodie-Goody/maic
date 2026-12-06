# Part B diagnostic: is the poor stand-in match real or a timing bug? (auto-generated)

## Time check: archive bars vs provider bars, same minutes

| symbol | archive_first | provider_first | minutes_both | median_close_diff_bps | best_shift_min (close match) |
|---|---|---|---|---|---|
| BTCUSDT | 2025-01-01 00:00:00+00:00 | 2025-06-28 06:00:00+00:00 | 264960 | 0.000 | 0 |
| ETHUSDT | 2025-01-01 00:00:00+00:00 | 2025-06-28 06:01:00+00:00 | 264960 | 0.000 | 0 |
| SOLUSDT | 2025-01-01 00:00:00+00:00 | 2025-06-28 06:01:00+00:00 | 264960 | 0.000 | 0 |

best_shift_min = shift of the archive clock that best matches the provider's close prices (0 = aligned).

## Offset scan: matches (+-2 min) with the stand-in shifted; top 5 shifts per stand-in

| proxy | shift_min | matches |
|---|---|---|
| sweep_bps_per_m | 1 | 11 |
| sweep_bps_per_m | -1 | 10 |
| sweep_bps_per_m | -2 | 9 |
| sweep_bps_per_m | 2 | 9 |
| sweep_bps_per_m | -12 | 8 |
| amihud_bps_per_m | 57 | 4 |
| amihud_bps_per_m | 55 | 3 |
| amihud_bps_per_m | 56 | 3 |
| amihud_bps_per_m | 53 | 2 |
| amihud_bps_per_m | 54 | 2 |

Matches at shift 0 vs the best shift tell whether timing is off.

## Event study (median over events, mean over coins; values relative to the day's median)

| around | series | -30 | -10 | -5 | -2 | -1 | 0 | 1 | 2 | 5 | 10 | 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| amihud_bps_per_m events | real 2-bps depth | 0.985 | 1.026 | 1.000 | 1.024 | 1.032 | 1.053 | 1.059 | 1.025 | 1.022 | 1.019 | 1.038 |
| real depth events | amihud_bps_per_m | 1.101 | 0.902 | 0.882 | 0.789 | 0.659 | 0.532 | 0.484 | 0.607 | 0.637 | 0.746 | 0.836 |
| real depth events | sweep_bps_per_m | 1.049 | 1.088 | 1.103 | 1.114 | 0.997 | 1.152 | 1.365 | 1.351 | 1.289 | 1.238 | 1.170 |
| sweep_bps_per_m events | real 2-bps depth | 0.956 | 0.933 | 0.930 | 0.892 | 0.890 | 0.905 | 0.930 | 0.934 | 0.929 | 0.920 | 0.925 |
