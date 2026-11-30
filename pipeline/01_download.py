"""Stage 1: download raw hourly trades + L2 order-book files from CryptoHFTData.

Put your free API key in the environment first (never in code or chat):
    echo 'CRYPTOHFTDATA_API_KEY=...' >> .env     # or export it in your shell

Two-week sample (Trello Step 3):
    python pipeline/01_download.py --root gs://YOUR_BUCKET/maic_v2 \\
        --venues binance bybit okx --symbols BTCUSDT ETHUSDT SOLUSDT \\
        --start 2026-10-01 --end 2026-10-14 --workers 8

Quick check (one hour, one coin, all venues, trades + book = 6 files):
    python pipeline/01_download.py --root data/test --symbols BTCUSDT \
        --start 2026-10-01 --end 2026-10-01 --hours 12

Re-running the same command resumes: hours already downloaded are skipped.
If OKX files come back "missing", the OKX symbol format may differ: try
    --symbol-override okx:BTCUSDT=BTCUSDT
"""

import argparse
import json
import logging
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

# Each worker may use at most 2 CPU threads (else 12 workers x 8 threads fight).
os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("GCE_METADATA_MTLS_MODE", "none")
REPO = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.data.cryptohftdata import Client, download_range  # noqa: E402


def load_dotenv_if_present():
    env = REPO / ".env"
    if env.exists():
        import os
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def rss_mb() -> float | None:
    """This process's memory use in MB (Linux)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def status_writer(path: Path, argv: list[str]):
    """Write the status file the watchdog reads (atomic replace)."""
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(progress: dict):
        doc = {"pid": os.getpid(), "argv": argv, "cwd": str(REPO), "started": started,
               "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "rss_mb": rss_mb(), **progress}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, default=str))
        tmp.replace(path)
    return write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="local folder or gs://bucket/prefix")
    ap.add_argument("--venues", nargs="+", default=["binance", "bybit", "okx"])
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--kinds", nargs="+", default=["trades", "orderbook"])
    ap.add_argument("--start", required=True, type=date.fromisoformat)
    ap.add_argument("--end", required=True, type=date.fromisoformat)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--log-file", default=str(REPO / "logs" / "download.log"))
    ap.add_argument("--status-file", default=str(REPO / "logs" / "download_status.json"))
    ap.add_argument("--hours", type=int, nargs="*", help="only these UTC hours, e.g. --hours 12 (quick tests)")
    ap.add_argument("--symbol-override", nargs="*", default=[],
                    help="venue:SYMBOL=VENUE_SYMBOL, e.g. okx:BTCUSDT=BTC-USDT")
    args = ap.parse_args()
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.log_file)])
    load_dotenv_if_present()
    argv = [sys.executable, str(Path(__file__).resolve())] + sys.argv[1:]

    override = {}
    for item in args.symbol_override:
        left, right = item.split("=", 1)
        v, s = left.split(":", 1)
        override[(v, s)] = right

    client = Client()
    if not client.api_key:
        logging.warning("No CRYPTOHFTDATA_API_KEY found: running slowly (1 file/s, one worker).")
    m = download_range(args.root, args.venues, args.symbols, args.kinds, args.start, args.end,
                       workers=args.workers, client=client, symbol_override=override, hours=args.hours,
                       on_progress=status_writer(Path(args.status_file), argv))
    print(m.group_by("venue", "symbol", "kind", "status").len().sort("venue", "symbol", "kind", "status"))
    errors = m.filter(m["status"] == "error")
    if errors.height:
        print(f"\n{errors.height} errors, first few:")
        print(errors.select("venue", "symbol", "kind", "date", "hour", "detail").head(10))


if __name__ == "__main__":
    main()
