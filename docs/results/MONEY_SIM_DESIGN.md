# Money simulation: design (fixed BEFORE it runs)

Status: APPROVED 4 Dec 2026 (creative lead: sizes 25/50/100%, 30 min in 6 slices, execute the rest now).
This file and its config are now frozen;
any later change is logged in `ITERATIONS.md` with the reason.

## Question

If a trader acts on the warnings, how much does it save on trading costs, and is the saving
bigger than what the simple state rule, the clock, or random warnings would give?

## Data (already on disk, nothing new to download)

The per-second order-book photos (`photos/`, 17 months, 9 series): for every second, the mid
price, the spread, and the money waiting within 1, 2, 5, 10 and 25 bps of the mid on each side.
Test months only (the same 14 walk-forward months as the models; OKX only after the lock box).

## The trader

* **Orders arrive at random times**, about one every 15 minutes per series (Poisson, fixed seed),
  half buys and half sells, so roughly 45,000 orders per series over the 14 test months.
* **Size:** fixed in USDT per series, set from the *training* months only: 25%, 50% and 100% of the
  median one-side depth within 2 bps. Three sizes are reported. Orders that would not fit inside the
  known book at that second (e.g. Bybit BTC/ETH reach only ~3–5 bps) are counted as "did not fit"
  and reported, never silently dropped.
* **Default execution (no warnings):** split the order evenly over the next 30 minutes
  (6 slices, one every 5 minutes): a standard TWAP.
* **With warnings:** if a warning is on when a slice is due, **execute everything that is left at
  once**, before the book thins. (The warning says "the book is likely to thin within 30 minutes",
  so trading earlier is the sensible reaction.)

## Cost of one slice

A market order walks the book: buys use the ask side, sells the bid side. From the photo at that
second, the money available at each distance from the mid (half-spread, 1, 2, 5, 10, 25 bps) gives a
piecewise-linear depth curve; the slice's average fill distance from the mid, in bps, is its cost.
Our own trades do not change later photos (orders are small relative to depth; stated as a
limitation). Fees are left out: they are the same with and without warnings.

Two cost measures:
1. **Impact cost:** average fill distance from the mid at the moment of each slice (the cost the
   warning is meant to cut).
2. **Implementation shortfall:** average fill price against the mid when the order arrived. This
   includes price moves during the 30 minutes; with half buys and half sells it averages out, but
   it is reported for completeness.

## Policies compared (same orders, same seconds)

| Policy | Warning comes from |
|---|---|
| TWAP, no warnings | none (the reference) |
| XGBoost (frozen) | its own cut for that month (chosen on training data) |
| Logistic regression (frozen) | its own cut |
| State rule | its own cut |
| Clock | its own cut |
| Random warnings | same share of warning time as XGBoost, placed at random (placebo) |
| Perfect foresight | warning exactly when an event starts within 30 min (upper bound) |
| Same alarm budget | every scorer also at 1%, 2%, 5% of time in warning (top-scored minutes per month) |

## Results reported

* Saving vs TWAP, in bps per order and in USDT per 1 million USDT traded, with 95% intervals from
  the same 1-day block bootstrap, and a paired comparison: model saving minus state-rule saving.
* For all orders, and for the orders that actually met a stress event (where the money is).
* Separately for buy and sell orders: sell orders are hurt when **buyers vanish**, which links the
  money result to the buyer-side finding.
* Per venue and per series; all rows and unscheduled rows.
* How many orders did not fit in the known book.

## What would count as a positive result

The frozen model saves more than TWAP **and** more than the state rule, with the paired
interval above zero, on unscheduled rows. Anything else is reported as it comes out.

## Known limitations (stated in the paper)

Depth bands, not the full order ladder (costs between bands are interpolated); no market impact of
our own trades; no latency or queue position; market orders only; Bybit BTC/ETH book reach limits
order size.

## Decisions (approved 4 Dec 2026)

1. Order sizes: 25%, 50% and 100% of the median one-side depth within 2 bps (training months).
2. Execution window: 30 minutes, 6 slices.
3. Reaction to a warning: execute everything that is left at once.
