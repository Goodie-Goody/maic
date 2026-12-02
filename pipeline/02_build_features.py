"""Stage 2: raw files -> monthly feature tables per series (+ the quality report).

Main study (CryptoHFTData raw files from stage 1), in the background:
    nohup .venv/bin/python pipeline/02_build_features.py --config configs/v2_base.yaml \\
        --raw-root gs://maic-v2-data/maic_v2 --data-root gs://maic-v2-data/maic_v2 \\
        --start 2025-06-28 --end 2026-11-28 --workers 9 > /dev/null 2>> logs/features.stderr &

    watch:   .venv/bin/python pipeline/status.py --job features --watch
    log:     tail -f logs/features.log

One job = one series x one month. Series run in parallel; the months of one
series run in order, each continuing the previous month's order book. A
finished month (features + saved book) is skipped on re-runs, so stopping and
starting again is safe. Each job also writes one
row of the data-quality report (logs/features_quality.jsonl, and at the end
{data_root}/quality/features_quality.parquet).

Long-history study (legacy Binance monthly trade parquet, trades only):
    python pipeline/02_build_features.py --config configs/v1_rerun.yaml --trades-root data/trades
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, TimeoutError, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from multiprocessing import get_context
from pathlib import Path

# Workers inherit these (set before polars is imported anywhere).
os.environ.setdefault("POLARS_MAX_THREADS", "1")
# hand freed memory back to the system quickly (polars' jemalloc, glibc), so a
# worker that just processed a huge hour doesn't keep holding gigabytes
os.environ.setdefault("_RJEM_MALLOC_CONF", "background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.data.feature_jobs import feature_path, init_worker, months_between, run_job, state_path  # noqa: E402
from maic.data.series import split_series_id  # noqa: E402
from maic.features.build import build_features  # noqa: E402

log = logging.getLogger("features")


def write_status(path: Path, doc: dict):
    doc["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    tmp.replace(path)


def clean_stale_tmp(max_age_h: float = 1.0):
    """Remove scratch files left by killed workers (they live in RAM, /dev/shm)."""
    if not io.TMP_DIR:
        return
    cutoff = time.time() - max_age_h * 3600
    n = 0
    for p in Path(io.TMP_DIR).glob("tmp*.parquet"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            pass
    if n:
        log.info("removed %d stale scratch files from %s", n, io.TMP_DIR)


def main_study(args, cfg):
    clean_stale_tmp()
    series = args.only or cfg.assets
    data_root = args.data_root or cfg.data_root
    if "YOUR_BUCKET" in data_root:
        sys.exit("data_root still says YOUR_BUCKET: pass --data-root gs://maic-v2-data/maic_v2")
    months = months_between(args.start, args.end)
    have = io.list_all(io.join(data_root, cfg.features_dir)) | io.list_all(io.join(data_root, "book_state"))
    feat_cfg = {**asdict(cfg.features), "windows_s": list(cfg.features.windows_s)}
    # per series: the months still to build, IN ORDER (each continues the previous month's book)
    todo, skipped = {}, Counter()
    for sid in series:
        todo[sid] = []
        for i, (first, last, ym) in enumerate(months):
            out = feature_path(data_root, cfg.features_dir, sid, ym)
            done = out in have and (args.no_book or state_path(data_root, sid, ym) in have)
            if done and not args.overwrite and not todo[sid]:
                skipped[sid] += 1                      # only skip a done prefix: later months need its book
                continue
            prev_ym = months[i - 1][2] if i else (date(first.year, first.month, 1) - timedelta(days=1)).strftime("%Y-%m")
            todo[sid].append({"sid": sid, "ym": ym, "first": first.isoformat(), "last": last.isoformat(),
                              "raw_root": args.raw_root, "data_root": data_root, "out": out,
                              "with_book": not args.no_book, "features": feat_cfg,
                              "state_in": None if args.no_book else state_path(data_root, sid, prev_ym),
                              "state_out": None if args.no_book else state_path(data_root, sid, ym)})
    jobs = [j for sid in series for j in todo[sid]]
    total = len(months) * len(series)
    log.info("%d series x %d months = %d jobs; %d already built, %d to do; %d workers "
             "(months of one series run in order)", len(series), len(months), total,
             sum(skipped.values()), len(jobs), min(args.workers, len(series)))

    status_path = Path(args.status_file)
    quality_path = Path(args.quality_file)
    argv = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:]
    per = {f"{v} {s} months": {"expected": len(months), "ok": 0, "exists": skipped.get(f"{v}.{s}", 0),
                               "missing": 0, "error": 0}
           for v, s in (split_series_id(sid) for sid in series)}
    counts = Counter(exists=sum(skipped.values()))
    errors: list[str] = []
    t0 = time.monotonic()

    def status(done_now: int, finished=False):
        rate_h = done_now / max(time.monotonic() - t0, 1e-9) * 3600
        left = len(jobs) - done_now
        write_status(status_path, {
            "name": "features", "unit": "months", "pid": os.getpid(), "argv": argv, "cwd": str(REPO),
            "started": started, "done": counts["exists"] + done_now, "total": total,
            "already_stored": counts["exists"], "ok": counts["ok"], "exists": counts["exists"],
            "missing": counts["missing"], "error": counts["error"],
            "files_per_s": round(rate_h / 3600, 4), "rate_text": f"{rate_h:.1f} months/h",
            "eta_h": round(left / rate_h, 2) if rate_h > 0 else None,
            "rss_mb": None, "recent_errors": errors[-5:], "finished": finished, "series": per, "heartbeat": True})

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    status(0)
    ctx = get_context("spawn")
    n_workers = min(args.workers, len(series))
    retries = Counter()
    i = 0
    running: dict = {}                   # future -> job
    queue = list(series)                 # series waiting for a free worker (one month in flight per series)

    def record(r):
        nonlocal i
        i += 1
        counts[r["status"]] += 1
        v, s_ = split_series_id(r["sid"])
        per[f"{v} {s_} months"][r["status"]] += 1
        q = r.get("quality") or {}
        if r["status"] == "error":
            errors.append(f"{r['sid']} {r['ym']}: {r.get('detail', '')[:250]}")
        log.info("%-16s %s  %-7s %7s bars  book valid %-6s  crossed %-7s  mid-trade gap %-6s bps  "
                 "gaps %-5s healed %-5s repairs %-6s  book from %-24s %5.0fs  peak %s MB %s",
                 r["sid"], r["ym"], r["status"], f"{q.get('bars', 0):,}",
                 q.get("book_valid_frac_mean"), q.get("book_crossed_frac_mean"), q.get("mid_trade_gap_bps_median"),
                 q.get("book_gaps"), q.get("book_heals"), q.get("book_repairs"), r.get("book_from", ""),
                 r["seconds"], r.get("pid_rss_mb"), r.get("detail", "")[:200] if r["status"] != "ok" else "")
        with open(quality_path, "a") as fh:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "quality"} | q, default=str) + "\n")
        status(i)

    while queue or running:
        pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, max_tasks_per_child=4,
                                   initializer=init_worker)
        try:
            for job in list(running.values()):            # resubmit what a broken pool lost
                running = {k: v for k, v in running.items() if v is not job}
                running[pool.submit(run_job, job)] = job
            while True:
                while queue and len(running) < n_workers:  # keep every worker busy
                    sid = queue.pop(0)
                    if todo[sid]:
                        job = todo[sid].pop(0)
                        running[pool.submit(run_job, job)] = job
                if not running:
                    break
                try:
                    f = next(as_completed(list(running), timeout=300))
                except TimeoutError:
                    status(i)                              # heartbeat: still alive, months still running
                    continue
                r = f.result()                             # raises BrokenProcessPool if its worker was killed
                job = running.pop(f)
                record(r)
                queue.append(job["sid"])                   # this series may send its next month
        except BrokenProcessPool:
            # a worker was killed (usually out of memory): retry the lost months with one worker fewer
            lost = list(running.values())
            n_workers = max(1, n_workers - 1)
            log.warning("a worker died (likely out of memory); retrying %d month(s) with %d workers",
                        len(lost), n_workers)
            running = {}
            for job in lost:
                retries[(job["sid"], job["ym"])] += 1
                if retries[(job["sid"], job["ym"])] > 2:
                    record({"sid": job["sid"], "ym": job["ym"], "status": "error", "seconds": 0,
                            "detail": "worker killed 3 times (out of memory?)"})
                    queue.append(job["sid"])
                else:
                    running[object()] = job                # placeholder key: resubmitted on the new pool
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    status(len(jobs), finished=True)

    # Combined quality report (latest row per series-month)
    if quality_path.exists():
        rows = [json.loads(line) for line in quality_path.read_text().splitlines() if line.strip()]
        rep = pl.DataFrame(rows, infer_schema_length=None).unique(["sid", "ym"], keep="last").sort("sid", "ym")
        io.write_parquet(rep, io.join(data_root, "quality", "features_quality.parquet"))
        log.info("quality report: %d series-months -> %s", rep.height,
                 io.join(data_root, "quality", "features_quality.parquet"))
    log.info("done: %s", dict(counts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-root", help="CryptoHFTData raw store (stage 1 output)")
    ap.add_argument("--data-root", help="where features go (default: data_root in the config)")
    ap.add_argument("--trades-root", help="legacy: {root}/{ASSET}/{YYYY-MM}.parquet trade files")
    ap.add_argument("--start", type=date.fromisoformat)
    ap.add_argument("--end", type=date.fromisoformat)
    ap.add_argument("--only", nargs="*", help="build just these series ids")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true", help="rebuild months that already exist")
    ap.add_argument("--no-book", action="store_true")
    ap.add_argument("--log-file", default=str(REPO / "logs" / "features.log"))
    ap.add_argument("--status-file", default=str(REPO / "logs" / "features_status.json"))
    ap.add_argument("--quality-file", default=str(REPO / "logs" / "features_quality.jsonl"))
    args = ap.parse_args()
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.log_file)])
    cfg = load_config(args.config)

    if args.raw_root:
        if not (args.start and args.end):
            ap.error("--start and --end are required with --raw-root")
        main_study(args, cfg)
    elif args.trades_root:
        for sid in args.only or cfg.assets:
            files = io.list_parquet(io.join(args.trades_root, sid))
            if not files:
                print(f"[skip] no trades for {sid}")
                continue
            trades = pl.concat([io.read_parquet(f, ["time", "price", "qty", "is_buyer_maker"]) for f in files])
            feats = build_features(trades, sid, cfg.features)
            print(f"[ok] {sid}: {feats.height:,} rows")
            io.write_asset_table(feats, args.data_root or cfg.data_root, cfg.features_dir, sid)
    else:
        ap.error("give --raw-root or --trades-root")


if __name__ == "__main__":
    main()
