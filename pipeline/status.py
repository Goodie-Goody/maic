"""Pretty view of the download (read-only; safe to run any time).

    .venv/bin/python pipeline/status.py            # one look
    .venv/bin/python pipeline/status.py --watch    # refresh every 10 s (Ctrl+C to stop watching)
    .venv/bin/python pipeline/status.py --bucket   # per-coin counts from the bucket (slower, ~1 min)
    .venv/bin/python pipeline/status.py --job features --watch   # the feature build
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402

from maic import io, watchdog as wd  # noqa: E402
from maic.status_view import render, series_from_paths  # noqa: E402


def snapshot(status_file: Path, bucket_series):
    status = json.loads(status_file.read_text()) if status_file.exists() else None
    alive = wd.pid_alive(status.get("pid"), wd.script_of(status)) if status else False
    return render(status, alive, bucket_series)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="download", help="download | features (which status file to show)")
    ap.add_argument("--status-file", help="default: logs/<job>_status.json")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=float, default=10)
    ap.add_argument("--bucket", action="store_true", help="count stored files per coin in the bucket")
    ap.add_argument("--root", default="gs://maic-v2-data/maic_v2")
    args = ap.parse_args()
    console = Console()
    status_file = Path(args.status_file or REPO / "logs" / f"{args.job}_status.json")

    bucket_series = None
    if args.bucket:
        with console.status("counting files in the bucket ..."):
            status = json.loads(status_file.read_text()) if status_file.exists() else {}
            per = (status.get("total") or 0) // 18 or None
            bucket_series = series_from_paths(io.list_all(io.join(args.root, "raw")), per)

    if not args.watch:
        console.print(snapshot(status_file, bucket_series))
        return
    try:
        with Live(snapshot(status_file, bucket_series), console=console, refresh_per_second=1) as live:
            while True:
                time.sleep(args.every)
                live.update(snapshot(status_file, bucket_series))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
