"""Build features month by month, many series in parallel, resumable.

One job = one series (e.g. binance.BTCUSDT) x one calendar month. Each job
replays one extra day before the month (lead-in) so rolling windows and the
order book are warm at the month's first minute, then keeps only that month.
A finished month is a file in {data_root}/features/{series}/{YYYY-MM}.parquet,
so a re-run skips it. Each job also returns a per-month quality row (book
validity, crossed share, depth coverage, missing trade hours ...): together
they are the Step 4 quality report, without replaying the books twice.
"""

from __future__ import annotations

import os
import time
import traceback
from datetime import date, datetime, timedelta, timezone

import polars as pl

from maic import io
from maic.config import FeatureConfig
from maic.data.cryptohftdata import VENUES, venue_symbol
from maic.data.series import build_series, split_series_id


def months_between(start: date, end: date) -> list[tuple[date, date, str]]:
    """[(first day, last day, 'YYYY-MM')] covering start..end, clipped to it."""
    out, m = [], date(start.year, start.month, 1)
    while m <= end:
        nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        out.append((max(m, start), min(nxt - timedelta(days=1), end), m.strftime("%Y-%m")))
        m = nxt
    return out


def feature_path(data_root: str, features_dir: str, sid: str, ym: str) -> str:
    return io.join(data_root, features_dir, sid, f"{ym}.parquet")


def _mean(df: pl.DataFrame, col: str):
    return round(float(df[col].mean()), 4) if col in df.columns and df[col].len() and df[col].null_count() < df.height else None


def month_quality(feats: pl.DataFrame, stats: dict) -> dict:
    """One row of the quality report for one series-month."""
    q = {"bars": feats.height,
         "trades_present_share": _mean(feats, "qc_trades_present"),
         "trades_warm_share": _mean(feats, "qc_trades_warm"),
         "book_valid_frac_mean": _mean(feats, "qc_book_valid_frac"),
         "book_crossed_frac_mean": _mean(feats, "qc_book_crossed_frac"),
         "depth2_coverage_mean": _mean(feats, "qc_book_depth_2bps_coverage"),
         "depth2_null_share": round(float(feats["book_depth_2bps_min"].null_count() / max(feats.height, 1)), 4)
         if "book_depth_2bps_min" in feats.columns else None,
         "reach_bps_median": round(float(feats["qc_book_reach_bps_min"].median()), 3)
         if "qc_book_reach_bps_min" in feats.columns and feats["qc_book_reach_bps_min"].drop_nulls().len() else None,
         "spread_bps_median": round(float(feats["book_spread_bps_mean"].median()), 5)
         if "book_spread_bps_mean" in feats.columns and feats["book_spread_bps_mean"].drop_nulls().len() else None}
    # stats include the one-day lead-in
    q.update({k: stats.get(k) for k in ("trade_hours", "book_hours", "book_hour_breaks", "book_gaps",
                                         "book_snapshots", "book_rows")})
    return q


def run_job(job: dict) -> dict:
    """Build and store one series-month. Never raises: errors come back in the result."""
    t0 = time.monotonic()
    sid, ym = job["sid"], job["ym"]
    out = {"sid": sid, "ym": ym, "status": "ok", "seconds": 0.0}
    try:
        venue, symbol = split_series_id(sid)
        ex = VENUES.get(venue, venue)
        vsym = venue_symbol(ex, symbol)
        raw = io.join(job["raw_root"], "raw", ex)
        known = io.list_all(io.join(raw, "trades", vsym)) | io.list_all(io.join(raw, "orderbook", vsym))
        first, last = date.fromisoformat(job["first"]), date.fromisoformat(job["last"])
        cfg = FeatureConfig(**job["features"])
        feats, stats = build_series(job["raw_root"], venue, symbol, first - timedelta(days=1), last, cfg,
                                    with_book=job["with_book"], known=known)
        lo = datetime(first.year, first.month, first.day, tzinfo=timezone.utc)
        hi = datetime(last.year, last.month, last.day, tzinfo=timezone.utc) + timedelta(days=1)
        feats = feats.filter((pl.col("time") >= lo) & (pl.col("time") < hi))
        if feats.is_empty():
            out.update(status="missing", detail="no bars in this month")
        else:
            io.write_parquet(feats, job["out"])
            out.update(quality=month_quality(feats, stats))
    except FileNotFoundError as e:
        out.update(status="missing", detail=str(e))
    except Exception as e:  # noqa: BLE001 — report, keep the other jobs going
        out.update(status="error", detail=f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-400:]}")
    out["seconds"] = round(time.monotonic() - t0, 1)
    out["pid_rss_mb"] = _rss_mb()
    return out


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):              # peak memory of this worker
                    return round(int(line.split()[1]) / 1024)
    except OSError:
        return None


def init_worker(threads: int = 1):
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
