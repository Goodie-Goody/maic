# MAIC v2 — Data report (CryptoHFTData spot, Jun 2025 → Nov 2026)

Living document: every data problem found, how it was measured, and what the
pipeline does about it. Numbers come from runs on `pipeline-vm`; the commit
that handles each issue is given so the treatment can be checked in code.
Raw files are never edited: problems are **flagged and excluded**, or the
rebuild is made robust to them.

Last updated: 4 Dec 2026.

---

## 1. Source and scope

| Item | Value |
|---|---|
| Provider | CryptoHFTData (paid API), hourly Parquet files (zstd) |
| Venues (spot) | Binance (`binance_spot`), Bybit (`bybit_spot`), OKX (`okx_spot`) |
| Pairs | BTC-USDT, ETH-USDT, SOL-USDT (OKX names them `BTC-USDT` …) |
| Data kinds | trades; L2 order book (snapshots + incremental updates) |
| Period requested | 2025-06-28 → 2026-11-28 (UTC) |
| Series | 3 venues × 3 pairs = 9; × 2 kinds = 18 file series |
| Stored at | `gs://maic-v2-data/maic_v2/raw/{venue}_spot/{kind}/{SYMBOL}/{YYYY-MM-DD}/{HH}.parquet` |

Provider documentation describes the file layout and states "full L2 depth,
with snapshots and all incremental updates", but gives no column dictionary
on its main docs page. None of the issues below were documented there.

## 2. Download completeness

| Measure | Value |
|---|---|
| Hourly files expected | 224,208 |
| Stored | 223,371 |
| Missing (provider has no file) | 837 (0.37%) |
| Download errors | 0 |

Missing hours are not random: they form **outage blocks**, nearly identical
for every pair on a venue (so a venue/collector outage, not a pair problem).

| When (UTC) | Venue | Approx. length |
|---|---|---|
| 2025-06-28 00:00–05:00 | all | 6 h (provider history starts ~06:00) |
| 2025-09-12 | OKX (some series) | 1 h |
| 2026-04-04 → 04-05 | Binance | ~40 h |
| 2026-04-09 → 04-10 | Binance | ~18 h |
| 2026-04-09 → 04-10 | OKX | ~11 h |
| 2026-04-11 → 04-14 | Bybit (trades and book) | ~61 h continuous |
| 2026-06-23 → 06-25 | OKX | ~51 h continuous |

Three venues dark within the same fortnight (April 2026) points to the
provider's recorder rather than the exchanges.

**Treatment:** a missing hour is a gap. Trade features in it are left empty
(not zero), the first 15 min after it are flagged not warm
(`qc_trades_warm`), the order book is invalid until re-anchored, and labels
whose 30-min horizon touches a gap are dropped (commit `b146290`,
`mark_trade_gaps`; label rule to be added in Step 6).

A second independent source (our own `crypto-lob-stream` capture) was
considered for patching and cross-checking and **rejected**: it has silent
gaps of its own, and it starts in June 2026 (Binance) / September 2026 (OKX,
Bybit), so it cannot cover the April 2026 outages.

## 2b. Exact sizes (measured 4 Dec 2026, `pipeline/07_sizes.py`, `docs/quality/sizes.md`)

The whole bucket prefix holds **229,542 files, 1.2 TB**. (Earlier estimates of ~450 GB were wrong: the
order-book files are much larger than the first samples suggested.)

| Raw data | Files | Size | Rows (messages / trades) |
|---|---|---|---|
| Binance order book | 37,177 | 368.9 GB | 31.6 billion |
| Bybit order book | 37,167 | 446.3 GB | 31.7 billion |
| OKX order book | 37,162 | 302.1 GB | 25.3 billion |
| Binance trades | 37,350 | 82.3 GB | 4.72 billion |
| Bybit trades | 37,167 | 20.3 GB | 0.91 billion |
| OKX trades | 37,348 | 17.6 GB | 0.52 billion |
| **Total** | **223,371** (+2 manifests) | **1.2 TB** | **88.5 billion book rows, 6.15 billion trades** |

Binance has 173 fewer order-book hour files than trade files (the April 2026 outages hit the book
feed harder).

| Built layers | Files | Size | Rows |
|---|---|---|---|
| Per-second order-book photos | 4,665 | 27.1 GB | 401.4 million (≈44.6 million per series = 516 days × 86,400 s) |
| 1-minute feature bars | 162 | 2.5 GB | 6.72 million (747,000 per series) |
| Buy/sell-side depth bars | 162 | 122 MB | 6.69 million |
| Book state at each month end | 162 | 101 MB | |
| Labels, main target | 162 | 42 MB | 6.72 million minutes; 4.94 million known; 4.77 million labelled; 110,280 positive (2.3%) |
| Labels, 4 robustness targets | 4 × 162 | 328 MB | |
| Events, main target | 9 | 78 KB | 3,835 events, 3,676 clean |

Per series (labelled minutes / positive minutes / clean events): Binance BTC 676k / 14.6k / 486,
ETH 677k / 16.0k / 532, SOL 676k / 15.5k / 518; Bybit BTC 508k / 11.2k / 372, ETH 640k / 15.5k / 515,
SOL 712k / 15.8k / 527; OKX BTC 295k / 6.9k / 230, ETH 295k / 7.3k / 244, SOL 295k / 7.6k / 252.

## 3. File formats differ by venue and over time

| | Binance | Bybit | OKX |
|---|---|---|---|
| Book depth carried by the feed | ~10,000 levels/side | 50 levels/side | 400 levels/side |
| `first_update_id` | present | empty | empty |
| `final_update_id` | present | present | present |
| `prev_final_update_id` | empty | empty | empty before Oct 2026, present after |
| `order_count` column | — | present (2025) | absent in 2025 files, present by Oct 2026 |
| Time unit of timestamps | varies; detected from magnitude (s/ms/µs/ns) | | |
| Price / quantity | stored as text | | |

**Consequence for the target:** Bybit's 50 levels reach only ~3.3 bps (BTC),
~5.3 bps (ETH), ~42 bps (SOL) from the mid. **2 bps** is the widest band
covered 100% of the time on every venue and pair, so the stress target is
depth within 2 bps. Bands a venue does not cover are stored as empty, never
as an under-count (commit `dd7095a`).

## 4. Snapshot regimes (when can the order book be rebuilt?)

Measured on one full day per month (the 15th; 28/29 Jun for June 2025), all
24 hour files, with `pipeline/diag_snapshots.py`. "Chained" = share of
update messages whose ids link to the previous message (so a lost message
would be detectable).

| Period | Binance | Bybit | OKX |
|---|---|---|---|
| Jun 2025 | 175 snapshots on the first day, then almost none | snapshots plentiful | **no snapshots** |
| Jul 2025 – Aug 2026 | ~0 per day (a few in Apr & Jul 2026) | deep-book snapshots a few per day | **none until Apr 2026**; 2–7/day Apr–Aug 2026 |
| Sep 2026 | ~25/day | ~8/day | ~30/day |
| Oct – Nov 2026 | ~25/day (≈ hourly) | 25–62/day | ~25/day, ids chained |

The provider appears to have switched to regular (≈ hourly) snapshots on all
venues around September 2026.

**Consequences:**

* **OKX before April 2026 cannot be rebuilt** (no starting snapshot, no id
  links). OKX, the held-out test venue, is therefore evaluated on
  **April–November 2026** only (decision 1 Dec 2026). OKX trades are complete
  for the whole period.
* Binance and Bybit can be rebuilt **by carrying the book forward** from a
  snapshot, month after month, as long as update ids chain (commit
  `4b36c80`).

## 5. Binance 2025: messages stored out of order

Example: `binance BTCUSDT 2025-07-01 13:00` — 35,968 messages, of which
**4,340 are out of time order** in the file (whole 100 ms messages displaced
by a few seconds). Read top to bottom this looks like 10,140 chain breaks
and 4,340 "backwards" messages; the first full-month test therefore showed
~35,700 apparent gaps in July 2025 and the book was never valid.

After sorting messages by update id: **0 breaks**, and none across the
boundary with the next hour file (that file starts exactly where this one
ends). So no messages were lost — only stored out of order.

**Treatment:** Binance messages are put back in update-id order before the
rebuild (ids only ever increase; rows within a message keep their order).
Commit `4dc6e7d`; a test shuffles messages and fails without the sort.

*Period affected (scan of every Binance hour file, 14 Dec 2026,
`pipeline/16_binance_order_check.py scan`):* only **June 2025** (13 of 66 hours) and
**July 2025** (67 of 744 hours). In July about 12% of BTC and ETH messages (9% of SOL) sit
before a message with a lower update id. Every month from August 2025 to November 2026 is
in order. No test month is affected: July 2025 is training data in every fold, and June 2025
is before the study window.

*Stored-order rebuild (14–15 Dec 2026, `pipeline/16_binance_order_check.py compare`,
`docs/results/order_check/`):* the two months rebuilt both ways with the frozen pipeline,
BTC/ETH/SOL (6 series-months; 134,808 minutes known in both).

| | id-sorted (study) | stored order (provider's advice) |
|---|---|---|
| Minutes with a usable book (mean over series-months) | 99.26% | 90.06% |
| Lost-message alarms, July 2025 (BTC / ETH / SOL) | 27 / 30 / 30 | 48,066 / 20,187 / 29,137 |
| Stress events, July 2025 (BTC / ETH / SOL) | 32 / 24 / 31 (87) | 32 / 15 / 21 (68) |

* Where both books are usable, 2-bp depth is the same in most minutes: median difference 0,
  more than 1% apart in 2.95% of minutes (0% for BTC in July; about 4% for ETH and SOL).
* Replaying in stored order makes the rebuild see a lost message every time an update id
  arrives lower than the one before; each alarm stops the book being trusted until it heals,
  which is why a tenth of minutes become unusable.
* 67 of the 68 stored-order events (98.5%) have an id-sorted event starting within 2 minutes:
  sorting does not create different events. 20 id-sorted events (1 BTC, 9 ETH, 10 SOL) have
  no stored-order counterpart. Not checked one by one: the run did not save event times, so
  whether they all fall in minutes where the stored-order book was unusable is likely (the
  stored-order rebuild cannot see an event where it has no book) but not shown.
* June 2025 has 66 hours of data, too short for the 7-day stress line, so no events either way.

**Verdict:** the id sort stays. Stored order loses a tenth of the book and finds a subset of
the same events. At most 20 events in one training month (July 2025) depend on the choice; no
test month does. The paper's data section states the provider's view and this result.

*Provider's view (reply received 9 Dec 2026, see section 11):* CryptoHFTData
advises keeping the stored update order for replay, and says a consecutive id
chain after a sort does not prove that the original timing or the replay is
correct. Our reading: applying Binance diffs in update-id order is what
Binance's own documentation prescribes, so the book *state* sequence is right;
what the sort cannot establish is the *time* each state is stamped with, which
can be off by the few seconds the messages were displaced. The stored-order
rebuild above was run to test this.

## 6. Bybit 2025–mid 2026: two feeds mixed in one file

Example: `bybit BTCUSDT 2025-07-02 15:00` — 6.15 M rows:

| Message type | Messages | Rows per message | Id sequence |
|---|---|---|---|
| "snapshot" | 63,038 (every 10–20 ms) | always ≤ 6 | ~16.5 M (its own) |
| "update" | 120,917 | median 15, max 2,028 | ~38.5 M (separate) |

The tiny "snapshots" are a **top-of-book feed** interleaved with the deep
book's updates. Treated as snapshots, each one wiped the deep book to ~3
levels many times a second (observed book: 1–8 levels instead of 50), and
mixing two id sequences made chaining look partial (40–86%).

**Treatment:** any "snapshot" message with fewer than 20 rows is dropped (a
real full-book snapshot has 100+ rows); the deep feed is chained by
`final id = previous + 1` (commit `3a853b4`). After the fix the July 2025
book holds 50/50 levels.

Busy Bybit hours in July 2025 reach **~10 M rows**; reading them as text
needed > 4 GB per process. Files are now read and converted in a streaming
way and huge hours replayed in quarter-hour pieces (commits `3a853b4`,
`193d946`).

*Open:* exact date the top-of-book feed stops (chaining reaches 1.0 by June
2026).

## 7. Lost messages and self-healing

A lost update message (genuine gap in the id chain) used to invalidate the
book until the next snapshot — in 2025 that could be weeks. The rebuild now
**self-heals**: the book keeps updating, is marked not valid for a 10-minute
cooling-off, then trusted again; whenever the book is crossed, the older of
the two crossing levels is removed as a phantom (commit `3a853b4`).

**Validation** (`pipeline/validate_healing.py`): on 5–6 Oct 2026, where hourly
snapshots give the true book, the test book kept only the first snapshot and
had one update message deleted per hour on purpose:

| | Binance BTC | Bybit BTC |
|---|---|---|
| Deleted messages | 96 | 89 |
| 2 bps depth within 1% of truth, 10–60 min after a loss | 99.4% of seconds | 97–98% |
| Median depth error | 0 | 0 |
| Mid-price error (p99) | 0 bps | 0 bps |
| Crossed books | 0 | 0 |

## 7b. First rebuild test with all fixes (28 Jun – 3 Jul 2025)

BTC only; Binance anchored by the 28 Jun snapshots and carried into July.

| Series-month | Book valid | Crossed | Mid vs trade | Gaps (healed) | Crossed repairs | Notes |
|---|---|---|---|---|---|---|
| Binance BTC Jun 2025 (2.7 d) | 0.996 | 0.0 | 0.0005 bps | 5 | 1,809 | |
| Binance BTC Jul 1–3 | 0.993 | 0.0 | 0.0005 bps | 3 | 1,126 | |
| Bybit BTC Jun 2025 (2.7 d) | **0.18** | 0.0 | 0.0047 bps | **51,215** | 12,973 | deep feed does not chain in the first days |
| Bybit BTC Jul 1–3 | 1.0 | 0.0 | 0.0047 bps | 15 | 0 | 50/50 levels |

Notes:

* **Bybit 28–30 Jun 2025 is not usable** for the book (valid 18%); from July
  the feed chains and the book is valid throughout.
* Binance shows ~1–2 thousand **crossed-book repairs per month without
  matching gaps**, i.e. phantom levels appear even when no message is lost
  (cause not yet known; possibly levels the stream stops reporting). The
  repair keeps the book uncrossed, and the healing validation (section 7)
  shows the 2 bps depth still matches the truth. To be watched in the
  per-month report.
* **Bybit hour sizes** in July 2025 reach **19.7 M rows** (14:00, 1 Jul);
  reading/processing such an hour peaked at ~6 GB in one process before the
  streaming filter (commit after `0ba960f`).

## 7b-2. Carried-forward books grow large (speed, not accuracy)

Carrying a book for months (Binance, from the 28 Jun 2025 snapshots) means it
accumulates every price level ever seen, near or far. By 31 Aug 2025 the
Binance BTC book held **82k bid / 118k ask levels** and ETH 80k / 55k, versus
12–13k for SOL and ~2–2.5k once hourly snapshots reset the books (Nov 2026).
These far levels are genuine but irrelevant to depth within 25 bps; scanning
them every second made one Binance BTC month take ~2 h.

**Treatment:** the per-second photo now scans a "near" copy of the book
(levels within 100 bps of the mid, refreshed whenever the mid moves 50 bps);
the full book is still kept and updated exactly, and level counts / reach
still use it. Tested identical to a full scan on a book drifting ~6% with
far levels (`test_near_window_gives_identical_photos_on_a_wide_drifting_book`);
12× faster on a 100k-level book.

## 7c. What the rebuild stores

| Folder | Content | Use |
|---|---|---|
| `raw/` | downloaded hourly files (1.2 TB, 223,371 files; see 2b) | the source; never edited |
| `photos/{series}/{YYYY-MM}/{YYYY-MM-DD}.parquet` | one row per second: valid, best bid/ask, mid, spread, depth within 1/2/5/10/25 bps per side, level counts, crossed, reach, snapshot age | re-make bars of any size, or a per-second target, without rebuilding |
| `book_state/{series}/{YYYY-MM}.npz` | the full book at each month end | rerun any single month on its own |
| `features/{series}/{YYYY-MM}.parquet` | 1-minute bars: trade + book features, qc flags | model inputs |
| `quality/` | per series-month report; per hour raw checks | this report |

The full book (all levels, every second) is not stored: terabytes, and
recoverable from `raw/` + `book_state/`.

## 8. Checks run on every rebuilt month (quality report)

Written to `quality/features_quality.parquet` (one row per series-month) and
`quality/raw_hours/{series}/{month}.parquet` (one row per hour file):

* **Checkpoint 1 — raw hours:** rows outside the hour, time going backwards,
  impossible prices/sizes, unknown sides/types, duplicate trade ids. Hours
  with > 5% bad rows are treated as missing.
* **Checkpoint 2 — rebuilt book:** valid share, crossed share, mid vs last
  trade price (bps), depth when freshly anchored vs > 1 day since a
  snapshot, gaps, heals, repairs, top-of-book messages dropped.
* **Checkpoint 3 — features:** missing-value shares and ranges (to do).

First results (test months, Sep–Oct 2026, all 9 series): book valid 1.0,
crossed 0.0, mid-vs-trade gap 0.0006 bps (Binance BTC) to 0.42 bps (SOL,
≈ half a price tick).

## 8b. Results of the full rebuild (3 Dec 2026)

All 162 series-months built, 0 errors (`docs/quality/`: `series_months.csv`,
`usable.csv`, `feature_checks.csv`, `flags.md`).

**Usable order-book months** (book valid ≥ 90% of seconds, crossed < 1%):

| Series | Usable | Not usable | Why |
|---|---|---|---|
| Binance BTC / ETH / SOL | 17 / 18 | 2026-04 | April 2026 outages (4–5, 9–10 Apr) |
| Bybit BTC, ETH | 15 / 18 | 2025-06, 2026-04, 2026-05 | first 2.7 days unchained; Apr outage (11–14 Apr); May 2026 chaining still partial |
| Bybit SOL | 17 / 18 | 2025-06 | first 2.7 days |
| OKX BTC / ETH / SOL | 7 / 18 | 2025-06 → 2026-04 | no snapshots before Apr 2026; April also has outages |

**Consequence:** the OKX transfer test runs on **May–November 2026** (7
months). Unusable months are excluded by month for the book target; within
usable months, single minutes with an invalid book are excluded by the qc
flags.

**Usable trade months** (hour files present for ≥ 95% of bars): all, except
Bybit (all pairs) April 2026 (the 61-hour outage).

**Checkpoint 3 (features):**
* No infinite values. Missing values in trade features come from outages and
  warm-up after them (expected).
* **size_HHI slightly negative in 41 series-month-features** (2–43 bars each):
  a rounding remainder of rolling sums after a very large trade leaves the
  window. Fixed in code (rolling sums of non-negative quantities floored at 0,
  HHI clipped to [0, 1]); for the files already built, the same clip is
  applied when loading (`fix_known_feature_issues`), so no rebuild needed.
* **Bybit deep bands are unreliable (BTC, ETH).** Depth within 25 bps is
  missing for whole months (BTC: Jul–Sep 2025, Dec 2025–Mar 2026,
  Oct–Nov 2026; ETH: Jul–Aug 2025), and the monthly medians of the 10 and
  25 bps depth jump by 5–95× from one month to the next (e.g. Bybit BTC
  10 bps: 9.6M USDT in Sep 2025, 0.38M in Oct 2025, 3.1M in Nov 2025).
  Binance and OKX show no such jumps, and the **2 bps depth (the target)
  stays steady on all venues**. Cause: Bybit's 50 levels per side (section 3)
  reach only ~3–5 bps on BTC/ETH, so 10/25 bps values exist only in the
  rare minutes when the book is thin and spread out; their medians describe
  those minutes, not the month. **Treatment:** Bybit BTC/ETH depth bands
  beyond 5 bps are not used as model features; the target (2 bps) is
  unaffected.

## 8c. Stress target sanity (Step 6, 3 Dec 2026)

Run: `pipeline/03_make_labels.py`; report in `docs/labels/` (`summary.md`,
`monthly.csv`, `series.csv`, `clean_events.csv`).

| | Binance (each coin) | Bybit (each coin) | OKX (each coin, May–Nov 2026) |
|---|---|---|---|
| Events | 502–552 | 453–546 | 232–253 |
| Clean (start known) | 486–532 | 372–527 | 230–252 |
| Clean events per known month | 31–34 | 27–35 | 34–37 |
| Known minutes | 92.5% | 80–98% | 40% (of the full period) |
| Target rate (labelled minutes) | 2.2–2.4% | 2.2–2.4% | 2.3–2.6% |

* About one event a day on every series: expected, because the threshold
  is relative (the lowest 1% of the past week).
* Events are short: median 2 min, 90% under 8 min, longest 129 min.
* Bybit BTC has 81 censored starts, almost all Jul–Oct 2025 (more lost
  messages, so more 10-minute healing periods).
* About half of clean events have an event on another venue (same coin)
  within ±15 min, and 40–60% on another coin (same venue): stress is often
  market-wide.
* **Events cluster at fixed clock times.** 21% start between 17:00 and 18:00
  New York time, most at **17:44** (21:44 UTC in summer, 22:44 in winter),
  **every day of the week, weekends included**, so it is not tied to
  exchange or futures trading hours; the cause is unknown (possibly a daily
  routine of market makers or the venues). A second cluster at **08:30 New
  York time** on weekdays (6% of events; US economic data releases), and a
  smaller one at 09:30–10:00 (US stock open, 10:00 data). Fridays have the
  most events (20%), Saturdays the fewest (9%). These are real depth drops,
  but a clock can forecast them. Consequences (agreed 3 Dec): a calendar
  baseline (New York time of day + day type) is added to the baselines, and
  results are reported for all rows and for rows whose 30-minute horizon
  avoids the scheduled windows (17:30–18:00 daily; 08:25–08:45 and
  09:25–10:10 on weekdays; `maic/calendar.py`).

## 8d. Robustness targets and "does an event matter?" (3 Dec 2026)

Fixed before any model result (`label_variants` in `configs/v2_base.yaml`);
reports in `docs/labels/{variant}/`. Clean events, all 9 series:

| Target | Clean events | Per known month (per series) | Target rate | Starts 17:00–18:00 NY |
|---|---|---|---|---|
| main (1% line, >= 2 min) | 3,676 | 27–37 | 2.2–2.6% | 21% |
| severe_duration (>= 5 min) | 1,249 | 9–12 | 0.6–0.9% | |
| severe_depth (0.5% line) | 2,330 | 18–23 | 1.3–1.5% | |
| bid_side (buy-side depth only) | 3,179 | 24–32 | 1.7–2.2% | 8% |
| clock_adjusted (vs usual depth at this NY time) | 3,356 | 27–38 | 1.9–2.6% | 7% |

* The clock-adjusted target removes most of the daily 17:44 cluster (21% →
  7%) but keeps the 08:30 cluster (6–7%): data releases are not daily, so on
  release days the drop is unusual for that time. As intended.
* The 17:44 dip is mostly on the **ask** side: only 8% of buy-side events
  start in that hour.
* Buy-side events are less often shared with another venue (22–41% vs ~50%).

**Does an event matter?** (`pipeline/03d_event_impact.py`, `docs/labels/impact.md`).
30 minutes after each clean event vs the same New York clock time on calm
nearby days (median ratio, share of events above 1):

| | |Δprice| | volatility | spread | depth 2 bps | volume | vol. below 7-day median at onset |
|---|---|---|---|---|---|---|
| all events (3,676) | 2.1× (73%) | 2.1× (90%) | 1.05× (78%) | 0.60× (7%) | 3.1× (88%) | 16% |
| unscheduled (2,452) | 2.4× (75%) | 2.3× (93%) | 1.06× (81%) | 0.58× (5%) | 3.6× (91%) | 11% |
| scheduled times (1,224) | 1.7× (67%) | 1.7× (84%) | 1.04× (74%) | 0.64× (10%) | 2.0× (80%) | 27% |
| lasting >= 5 min (750) | 3.0× (79%) | 3.1× (92%) | 1.16× (84%) | 0.45× (3%) | 4.9× (91%) | 15% |

Same pattern on every venue. Reading: after an event, depth stays ~40% lower
for half an hour while prices move twice as much and three times as much is
traded, so events are economically real, and longer events matter more.
The spread barely changes: in these liquid pairs stress shows up as **thin
depth, not a wider spread**, which supports depth (not spread) as the target.
Most events (84%) start when volatility is already above its weekly median:
stress and volatility go together, so the volatility rule is a serious
baseline and the paper must show the models beat it.

## 9. Trade data notes

* Trade counts vary strongly with market activity: e.g. Binance BTC
  ~100–500k trades/hour in Nov 2025 vs ~15–60k in Aug 2026.
* No duplicate or impossible trades found in spot checks; full counts come
  from checkpoint 1.

## 9b. Part B: Binance spot trade history, 2021–2025 (downloaded 5–6 Dec 2026)

Used only for Part B (out-of-sample crash test: Terra, May 2022; FTX, Nov 2022). Trades only, no
order book. Source: Binance's free public archive, data.binance.vision (spot, monthly trade files).
Code: `pipeline/01c_binance_history.py` (download, SHA-256 check, parquet), summary
`pipeline/01d_binance_history_summary.py`; full table `docs/quality/binance_history.md` / `.csv`.
Stored at `{data_root}/binance_history/trades/{SYMBOL}/{YYYY-MM}.parquet`, one manifest per month.

| Symbol | Months | Trades | Trade ids missing | Out of order |
|---|---|---|---|---|
| BTCUSDT | 60 | 5,186,922,567 | 0 | 0 |
| ETHUSDT | 60 | 3,168,156,905 | 0 | 0 |
| SOLUSDT | 60 | 1,800,542,968 | 0 | 0 |
| **Total** | 180 | **10,155,622,440** | 0 | 0 |

* **Every month's file passed Binance's checksum.** No month is absent for any symbol.
* **Discrepancy: Binance's own BTCUSDT March 2023 monthly file is incomplete.** It ends on 12 March;
  the 19 days from 13 to 31 March are missing from it. They were filled from Binance's daily files for
  those days. After filling, trade ids run without a gap (0 missing ids, 225,288,488 trades), so no
  trade is lost. v1 hit the same gap and filled it the same way, but did not document it.
* **Timestamp units changed.** Files up to December 2024 use milliseconds, from January 2025
  microseconds (a Binance format change). Detected per file and stored uniformly as microseconds, UTC.
* **Trade ids are continuous in every month** (id max − id min + 1 = rows), and no trade's time runs
  backwards within a month.

## 10. Open items

- [x] Per-month gap / heal / repair counts for all series (`docs/quality/series_months.csv`)
- [ ] Cause of Binance crossed-book repairs without gaps
- [ ] Bybit: first date the deep feed chains (between 30 Jun and 1 Jul 2025?)
- [x] Binance out-of-order period: first and last affected month (June and July 2025, section 5)
- [ ] Bybit top-of-book feed: last affected month
- [ ] OKX message ordering in Apr–Sep 2026 (no id links to check against)
- [x] Checkpoint 3 feature report (see 8b)
- [x] Ask the provider to confirm: Binance ordering, Bybit mixed feeds, snapshot policy change (Sep 2026) (reply 9 Dec 2026, section 11)
- [x] Binance out-of-order months: rebuild in stored order too and compare depth and events with the id-sorted rebuild (section 5: id sort kept)
- [ ] OKX spot June 2025: mark the provider-confirmed missing book hours (24–25 June) in the quality tables
- [ ] Public release of derived features or labels: send CryptoHFTData the output fields for review first
- [x] December 2026: why only 45–62% of Bybit minutes (54% OKX SOL) have a known label (section 12: zero stress line after the 4 Dec flash crash)

## 11. Provider reply (CryptoHFTData support, received 9 Dec 2026)

Answers to the questions in section 10, recorded as received:

| Our question | Provider's answer | What we do |
|---|---|---|
| Binance 2025 messages out of order: sort by update id? | Keep the stored update order for replay; a consecutive id chain after a sort does not prove the original timing or the replay is correct. Cannot confirm the period affected from our example. | Keep the id sort (it follows Binance's documented update order) but add a stored-order rebuild as a robustness check (section 10) and state the disagreement in the paper's data section. |
| Bybit: smaller snapshots are a separate top-of-book channel? | Cannot identify them as a particular channel from row counts alone. | Our separation stays an inference from the data, not a provider fact; say so wherever it is described. |
| Snapshot policy | Older files often have only connection or reconnection snapshots; newer files can include an hour-start checkpoint if the book is current. An empty-book replay cannot recover levels that did not change. | Consistent with section 4 (no starting snapshot means no rebuild; carry the book forward from a snapshot). |
| OKX gaps | Verified missing OKX spot book files in sample hours on 24–25 June (BTC, ETH, SOL vs USDT); matching trades exist for some of those hours. Not all reported intervals or the outage cause verified across the three venues. | Provider-confirmed gap. OKX before April 2026 is already outside the evaluation window, so no result changes. |
| Publishing | Their terms distinguish independent results from re-aggregated data; publication is not covered if readers can reconstruct the source data. They offered to review representative output fields before confirming a public release. | Paper results are fine. Before publishing any per-minute features or labels built from their data, send the field list for review. |

## 12. Our own capture used in Part B (crypto-lob-stream, GCP collector, checked 14 Dec 2026)

Window 7 Dec 13:00 to 14 Dec 00:00 UTC (155 h), the nine spot series, read from
`gs://crypto-lob-stream-2026-v2` with `lob-collector-ops/tools/gap_report.py`. Silences are
measured on the exchange's own clock and split into outages (the stream came back with a
fresh snapshot, a sequence gap or a reconnect, or stayed silent 5+ min) and quiet stretches
(the book did not change).

| Venue | Available | Outages (per series) | Longest | Sequence gaps | Delay median / p99 / worst |
|---|---|---|---|---|---|
| Binance | 99.991% | 4 (about 50 s in total) | 14 s | 0 | 0.11 / 0.13 / 9.3 s |
| Bybit | 99.988–99.989% | 9 (63–65 s) | 16 s | 0 | 0.11 / 0.14 / 8.4 s |
| OKX | 99.974–99.975% | 21–22 (140–145 s) | 18 s | 0 | 0.12 / 0.15 / 10.6 s |

* Every outage hits all three coins of ONE venue at the same second and ends with a fresh
  snapshot: the venue's websocket dropped and the collector reconnected. No outage hits all
  venues at once, so none is on the collector's side. OKX drops its connection most often
  (about three times a day).
* Quiet stretches: Bybit SOL 49 (147 s in total), OKX SOL 3 (9 s); none on BTC or ETH.
* **Discrepancy with the Part B design.** The design listed as known incidents two collector
  restarts (7 Dec ~14:16, 8 Dec ~19:48 UTC) and a collector stall on 8 Dec 14:47–15:07 UTC.
  On the exchange's clock none of them is an outage: the restarts lost under 3 s, and the
  stall was late processing (messages arrived late, worst delay about 10 s), not lost data.
  Those minutes stay in Part B, as the design said; this note records that they turned out
  not to be gaps.

*Part B result, 8–13 Dec 2026 (`pipeline/17b_source_check.py`, `docs/results/source_check/`;
rules fixed in `FRESH_DAYS_DESIGN.md`):* the nine series rebuilt from our capture with the
frozen pipeline and compared with the CryptoHFTData build, using CryptoHFTData's stress line
for both.

* Both sources know the same 8,640 minutes per series (0 known in only one).
* B1 depth: rank correlation 0.999 or more, median difference 0, all nine pass.
* B2 trade counts: seven pass (0.992–0.9996); **OKX ETH (0.986) and OKX SOL (0.935) fail.**
  Cause: OKX's `trades` channel, which our collector used, can merge the fills of one taker
  order at one price into a single message and reports how many in a `count` field that
  crypto-lob-stream 0.10 did not keep, so we count fewer trades on busy coins. Depth, the
  book and events are unaffected. crypto-lob-stream 0.11.0 stores it (`fill_count`).
* B3 events: all 11 events matched within 2 minutes, both ways (Bybit and OKX BTC had none).
* B4 warning scores (`pipeline/17c_b4_scores.py`, `B4.md`): the frozen models were refitted and
  reproduce Part A's stored test scores exactly (maximum difference 0), then scored on both
  sources. All nine pass: score rank correlation 0.9995–0.9999 on Binance and Bybit, 0.954–0.984
  on OKX (the transfer model); warnings at the frozen cut agree on 99.84–100% of minutes. Warning
  counts are identical except OKX ETH (43 vs 51 minutes) and OKX SOL (113 vs 116).
* B4 compares the minutes the model is scored on (target known). For Bybit and OKX SOL that is
  about half of the window (2,612–5,132 of ~8,600 minutes) because the CryptoHFTData labels mark
  the rest unknown: December known share 0.45–0.62 for Bybit and 0.54 for OKX SOL, against 0.95–1.0
  elsewhere (`docs/results/fresh_days/labels/monthly.csv`). The same rows are used for both
  sources. Cause, checked 15 Dec 2026: every one of those unknown minutes has a stress line of 0
  (the rule in `stress_labels`: a past-week 1% line of 0 makes "below the line" impossible, so the
  minute is unknown, not calm). The line is 0 because 2-bp depth fell to 0 in more than 1% of the
  previous week's minutes. Those zero-depth minutes sit almost entirely on 3–5 Dec, most of all
  4 Dec 22:00–24:00 UTC, on every venue at once (e.g. Bybit ETH: 58 on 4 Dec, 74 on 5 Dec, 35 in
  the hour from 23:00). That is the 4 Dec 2026 flash crash: Bitcoin fell to about $41,700 that
  evening, with about $3.6 billion of leveraged positions liquidated in a day, after a sell-off
  that began with the rumour that an AI lab had broken RSA-2048 and the 2 Dec post-quantum
  advisory (no break was shown; Bitcoin does not use RSA). For 8–13 Dec our own capture shows the
  same zero-depth minutes as CryptoHFTData, minute for minute (Bybit BTC 3/3, ETH 20/20, Binance
  BTC 4/4), so they are the market, not the provider. The line returns above 0 once the crash
  week leaves the 7-day window. The rule is the pre-registered one and is applied unchanged.

**Part B verdict (rules fixed 11 Dec 2026):** seven series agree on all four checks; OKX ETH and
OKX SOL agree on three of four, failing only B2 (trade counts), whose cause is the OKX fill
merging above. Our free capture reproduces the paper's depth, stress events and model warnings.

## 13. Discrepancy: OKX months (found 17 Dec 2026)

Section 4 plans OKX for April–November 2026. April 2026 does not pass the usable-month rule for any OKX
series (book valid in 70.3% of seconds; provider outages, section 2), as section 8b already lists (7 of 18
months usable). OKX therefore contributes **seven** months, May–November 2026, to every result. The lock-box
summary and the paper said eight; both are corrected. No label, score or verdict changes.
