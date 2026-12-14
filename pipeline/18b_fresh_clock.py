"""Fresh days, claim 6 (docs/results/FRESH_DAYS_DESIGN.md): does the 17:44 New York
cluster persist on 1-13 Dec 2026?

Holds if, pooled over the nine series, the event-start rate in 17:40-17:49 New York
is >= 5x the all-day rate AND 17:40-17:49 is the busiest 10-minute bin of the day.
Reads the clean (not start-censored) events written by pipeline/03_make_labels.py.

    python pipeline/18b_fresh_clock.py --config configs/v2_base.yaml
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402

LO, HI = datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 14, tzinfo=timezone.utc)
SERIES = [f"{v}.{s}" for v in ("binance", "bybit", "okx") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v2_base.yaml")
    ap.add_argument("--out", default=str(REPO / "docs/results/fresh_days/clock_1744.md"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    parts = []
    for sid in SERIES:
        p = io.join(cfg.data_root, cfg.events_dir, f"{sid}.parquet")
        if io.exists(p):
            e = io.read_parquet(p)
            parts.append(e.filter(~pl.col("start_censored") & (pl.col("start") >= LO) & (pl.col("start") < HI))
                          .select(pl.lit(sid).alias("series"), "start"))
    ev = pl.concat(parts) if parts else pl.DataFrame({"series": [], "start": []})
    ny = ev.with_columns(pl.col("start").dt.convert_time_zone("America/New_York").alias("ny"))
    # dt.hour()/dt.minute() are 8-bit integers: widen before multiplying, or 17 * 60 overflows
    ny = ny.with_columns(((pl.col("ny").dt.hour().cast(pl.Int32) * 60
                           + pl.col("ny").dt.minute().cast(pl.Int32)) // 10).alias("bin"))
    counts = ny.group_by("bin").len().sort("bin")
    total = ev.height
    target = (17 * 60 + 40) // 10
    n_target = counts.filter(pl.col("bin") == target)["len"].sum() if total else 0
    ratio = (n_target / total) * 144 if total else float("nan")
    busiest = counts.sort("len", descending=True)["bin"][0] if total else None
    holds = total > 0 and ratio >= 5 and busiest == target
    weaker = total > 0 and not holds and ratio > 1
    verdict = "holds" if holds else ("weaker" if weaker else "reversed / absent")
    top = counts.sort("len", descending=True).head(5)
    lines = ["# Fresh days, claim 6: the 17:44 New York cluster (1-13 Dec 2026)", "",
             f"Clean event starts, nine series pooled: {total}.",
             f"Starts in 17:40-17:49 New York: {n_target} ({ratio:.1f}x the all-day rate; rule: >= 5x).",
             f"Busiest 10-minute bin: {busiest // 6 if busiest is not None else '-'}:"
             f"{(busiest % 6) * 10 if busiest is not None else 0:02d} New York (rule: 17:40).",
             f"**Verdict: {verdict}.**", "", "Five busiest bins (New York):", ""]
    for b, n in top.iter_rows():
        lines.append(f"- {b // 6:02d}:{(b % 6) * 10:02d}: {n}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
