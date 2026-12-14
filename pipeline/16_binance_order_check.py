"""Binance message order: does sorting by update id change the results?

CryptoHFTData (reply of 9 Dec 2026, DATA_REPORT section 11) advises replaying
messages in the order they are stored, and notes that a clean update-id chain
after sorting does not prove the timing is right. Our rebuild sorts Binance
messages by update id (DATA_REPORT section 5). This script measures what that
choice changes.

Step 1, scan (cheap; reads one column per hour file):
    .venv/bin/python pipeline/16_binance_order_check.py scan \\
        --config configs/v2_base.yaml --raw-root gs://maic-v2-data/maic_v2 \\
        --start 2025-06-28 --end 2026-11-30
  For every Binance spot hour file: how many messages are stored out of update-id
  order. Writes docs/results/order_check/scan_hours.csv and scan_months.csv; the
  months with any out-of-order hour are the "affected months".

Step 2, compare (heavy; two full book rebuilds per series-month):
    nohup .venv/bin/python pipeline/16_binance_order_check.py compare \\
        --config configs/v2_base.yaml --raw-root gs://maic-v2-data/maic_v2 \\
        --workers 3 > logs/order_check.log 2>&1 &
  For every affected month (from step 1) and series: rebuild the book in
  update-id order (as the study does) and in stored order, then compare
  per minute (2-bp depth, book validity) and the stress events found with the
  study's event rule. Writes compare.csv and SUMMARY.md. Each finished
  series-month is saved, so a re-run skips it.
  --sample-days N rebuilds only the first N days of each month (quick look).

Nothing here touches December 2026 data or any model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import FeatureConfig, load_config  # noqa: E402
from maic.data import series as series_mod  # noqa: E402
from maic.data.cryptohftdata import VENUES, raw_hours, venue_symbol  # noqa: E402
from maic.labels.events import stress_labels  # noqa: E402

OUT = REPO / "docs" / "results" / "order_check"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
MATCH_MINUTES = 2          # events "match" if their starts are within this many minutes
DEPTH_TOL = 0.01           # a minute "differs" if 2-bp depth differs by more than 1%


# ---------------------------------------------------------------- step 1: scan
def _scan_one(path: str) -> dict:
    """Out-of-order count for one hour file: a message is displaced if its id is
    below the largest id seen before it in the file."""
    try:
        ids = io.read_parquet(path, columns=["final_update_id"])["final_update_id"].drop_nulls()
    except Exception as e:  # noqa: BLE001
        return {"path": path, "rows": 0, "out_of_order": -1, "error": str(e)[:200]}
    a = ids.cast(pl.Int64).to_numpy()
    if a.size == 0:
        return {"path": path, "rows": 0, "out_of_order": 0, "error": ""}
    run_max = np.maximum.accumulate(a)
    displaced = int((a[1:] < run_max[:-1]).sum())
    return {"path": path, "rows": int(a.size), "out_of_order": displaced, "error": ""}


def scan(args):
    OUT.mkdir(parents=True, exist_ok=True)
    ex = VENUES.get("binance", "binance")
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    jobs = []
    for sym in args.symbols:
        vsym = venue_symbol(ex, sym)
        known = io.list_all(io.join(args.raw_root, "raw", ex, "orderbook", vsym))
        for d, h, p in raw_hours(args.raw_root, ex, "orderbook", vsym, start, end, known):
            jobs.append((sym, d, h, p))
    print(f"scanning {len(jobs)} hour files with {args.threads} threads", flush=True)
    rows = []
    with ThreadPoolExecutor(args.threads) as pool:
        futs = {pool.submit(_scan_one, p): (sym, d, h) for sym, d, h, p in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            sym, d, h = futs[f]
            r = f.result()
            rows.append({"symbol": sym, "day": d.isoformat(), "hour": h, **{k: r[k] for k in ("rows", "out_of_order", "error")}})
            if i % 2000 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    hours = pl.DataFrame(rows).sort("symbol", "day", "hour")
    hours.write_csv(OUT / "scan_hours.csv")
    months = (hours.with_columns(pl.col("day").str.slice(0, 7).alias("month"))
              .group_by("symbol", "month")
              .agg(pl.len().alias("hours"),
                   (pl.col("out_of_order") > 0).sum().alias("hours_out_of_order"),
                   pl.col("out_of_order").clip(0).sum().alias("messages_displaced"),
                   pl.col("rows").sum().alias("rows"),
                   (pl.col("out_of_order") < 0).sum().alias("unreadable"))
              .sort("symbol", "month"))
    months.write_csv(OUT / "scan_months.csv")
    print(months.filter(pl.col("hours_out_of_order") > 0))
    aff = months.filter(pl.col("hours_out_of_order") > 0)["month"].unique().sort().to_list()
    print("affected months:", ", ".join(aff) if aff else "none")


# ------------------------------------------------------------- step 2: compare
def _build(raw_root, sym, first, last, feat_cfg, sort_by_id: bool):
    series_mod.SORT_BY_ID = {"binance"} if sort_by_id else set()
    ex = VENUES.get("binance", "binance")
    vsym = venue_symbol(ex, sym)
    raw = io.join(raw_root, "raw", ex)
    known = io.list_all(io.join(raw, "trades", vsym)) | io.list_all(io.join(raw, "orderbook", vsym))
    feats, stats = series_mod.build_series(raw_root, "binance", sym, first - timedelta(days=1), last,
                                           FeatureConfig(**feat_cfg), with_book=True, known=known)
    lo = datetime(first.year, first.month, first.day, tzinfo=timezone.utc)
    hi = datetime(last.year, last.month, last.day, tzinfo=timezone.utc) + timedelta(days=1)
    feats = feats.filter((pl.col("time") > lo) & (pl.col("time") <= hi))
    keep = {k: stats.get(k) for k in ("book_gaps", "book_heals", "book_repairs", "book_snapshots")}
    return feats, keep


def _events(feats, ev_cfg, bar_seconds):
    _, ev = stress_labels(feats, ev_cfg, bar_seconds)
    return ev.filter(~pl.col("start_censored")) if ev.height else ev


def _match(a: pl.DataFrame, b: pl.DataFrame) -> int:
    """Events in a with a start within MATCH_MINUTES of some start in b."""
    if a.is_empty() or b.is_empty():
        return 0
    bs = np.sort(b["start"].dt.epoch("s").to_numpy())
    n = 0
    for s in a["start"].dt.epoch("s").to_numpy():
        i = np.searchsorted(bs, s)
        near = [bs[j] for j in (i - 1, i) if 0 <= j < bs.size]
        n += any(abs(s - x) <= MATCH_MINUTES * 60 for x in near)
    return n


def compare_one(job: dict) -> dict:
    sym, ym = job["symbol"], job["month"]
    y, m = map(int, ym.split("-"))
    first = date(y, m, 1)
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    if job.get("sample_days"):
        last = min(last, first + timedelta(days=job["sample_days"] - 1))
    from maic.config import EventConfig
    ev_cfg = EventConfig(**job["events"])
    a, sa = _build(job["raw_root"], sym, first, last, job["features"], sort_by_id=True)
    b, sb = _build(job["raw_root"], sym, first, last, job["features"], sort_by_id=False)
    col, vcol = ev_cfg.measure, "qc_book_valid_frac"
    j = a.select("time", pl.col(col).alias("d_sorted"), pl.col(vcol).alias("v_sorted")).join(
        b.select("time", pl.col(col).alias("d_stored"), pl.col(vcol).alias("v_stored")), on="time", how="inner")
    both = j.filter(pl.col("d_sorted").is_not_null() & pl.col("d_stored").is_not_null()
                    & (pl.col("v_sorted") >= 0.9) & (pl.col("v_stored") >= 0.9))
    rel = ((both["d_stored"] - both["d_sorted"]).abs() / both["d_sorted"].abs().clip(1e-12)).to_numpy()
    ea, eb = _events(a, ev_cfg, job["bar_seconds"]), _events(b, ev_cfg, job["bar_seconds"])
    valid_sorted = float((j["v_sorted"].fill_null(0) >= 0.9).mean()) if j.height else float("nan")
    valid_stored = float((j["v_stored"].fill_null(0) >= 0.9).mean()) if j.height else float("nan")
    return {
        "symbol": sym, "month": ym, "days": (last - first).days + 1, "minutes": j.height,
        "valid_share_sorted": round(valid_sorted, 4), "valid_share_stored": round(valid_stored, 4),
        "minutes_compared": both.height,
        "depth_differs_share": round(float((rel > DEPTH_TOL).mean()), 4) if rel.size else None,
        "depth_median_rel_diff": round(float(np.median(rel)), 5) if rel.size else None,
        "depth_p99_rel_diff": round(float(np.quantile(rel, 0.99)), 4) if rel.size else None,
        "events_sorted": ea.height, "events_stored": eb.height,
        "sorted_matched_in_stored": _match(ea, eb), "stored_matched_in_sorted": _match(eb, ea),
        **{f"{k}_sorted": v for k, v in sa.items()}, **{f"{k}_stored": v for k, v in sb.items()},
    }


def compare(args):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    months_csv = OUT / "scan_months.csv"
    if not months_csv.exists():
        sys.exit("run the scan step first (scan_months.csv not found)")
    months = pl.read_csv(months_csv).filter(pl.col("hours_out_of_order") > 0)
    if args.months:
        months = months.filter(pl.col("month").is_in(args.months))
    done_path = OUT / "compare.jsonl"
    done = set()
    if done_path.exists():
        for line in done_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["symbol"], r["month"], r.get("sample_days")))
    feat_cfg = {**asdict(cfg.features), "windows_s": list(cfg.features.windows_s)}
    jobs = [{"symbol": r["symbol"], "month": r["month"], "raw_root": args.raw_root,
             "features": feat_cfg, "events": asdict(cfg.events), "bar_seconds": cfg.features.bar_seconds,
             "sample_days": args.sample_days}
            for r in months.iter_rows(named=True)
            if (r["symbol"], r["month"], args.sample_days) not in done]
    print(f"{len(jobs)} series-months to compare ({len(done)} already done)", flush=True)
    # spawn, not fork: forked workers inherit polars/GCS thread locks and can hang at 0% CPU
    import multiprocessing as mp
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(compare_one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {j['symbol']} {j['month']}: {type(e).__name__}: {e}", flush=True)
                continue
            r["sample_days"] = args.sample_days
            with open(done_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print(f"done {r['symbol']} {r['month']}: depth differs {r['depth_differs_share']}, "
                  f"events {r['events_sorted']}/{r['events_stored']}", flush=True)
    write_summary()


def write_summary():
    rows = [json.loads(x) for x in (OUT / "compare.jsonl").read_text().splitlines()]
    if not rows:
        return
    df = pl.DataFrame(rows, infer_schema_length=None).sort("symbol", "month")
    df.write_csv(OUT / "compare.csv")
    ea, eb = df["events_sorted"].sum(), df["events_stored"].sum()
    ma, mb = df["sorted_matched_in_stored"].sum(), df["stored_matched_in_sorted"].sum()
    lines = [
        "# Binance message order: id-sorted vs stored-order rebuild",
        "",
        "Generated by `pipeline/16_binance_order_check.py`. Why: CryptoHFTData advises replaying",
        "in stored order (DATA_REPORT section 11); the study sorts Binance messages by update id.",
        "",
        f"Series-months compared: {df.height}. Minutes known in both rebuilds: {df['minutes_compared'].sum():,}.",
        "",
        f"* 2-bp depth differs by more than {DEPTH_TOL:.0%} on "
        f"{(df['depth_differs_share'] * df['minutes_compared']).sum() / max(df['minutes_compared'].sum(), 1):.2%} "
        "of those minutes.",
        f"* Usable-book minutes: {df['valid_share_sorted'].mean():.2%} id-sorted vs "
        f"{df['valid_share_stored'].mean():.2%} stored order (mean over series-months).",
        f"* Stress events: {ea} id-sorted, {eb} stored order; {ma} of the id-sorted events "
        f"({ma / max(ea, 1):.1%}) have a stored-order event starting within {MATCH_MINUTES} min, and "
        f"{mb} of the stored-order events ({mb / max(eb, 1):.1%}) have an id-sorted one.",
        "",
        "Per series-month: `compare.csv`.",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    c = sub.add_parser("compare")
    for p in (s, c):
        p.add_argument("--config", default="configs/v2_base.yaml")
        p.add_argument("--raw-root", required=True)
        p.add_argument("--symbols", nargs="+", default=SYMBOLS)
    s.add_argument("--start", default="2025-06-28")
    s.add_argument("--end", default="2026-11-30")
    s.add_argument("--threads", type=int, default=16)
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--months", nargs="*", help="limit to these YYYY-MM months")
    c.add_argument("--sample-days", type=int, default=None)
    args = ap.parse_args()
    scan(args) if args.cmd == "scan" else compare(args)


if __name__ == "__main__":
    main()
