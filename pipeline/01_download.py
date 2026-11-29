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
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.data.cryptohftdata import Client, download_range  # noqa: E402


def load_dotenv_if_present():
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        import os
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="local folder or gs://bucket/prefix")
    ap.add_argument("--venues", nargs="+", default=["binance", "bybit", "okx"])
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--kinds", nargs="+", default=["trades", "orderbook"])
    ap.add_argument("--start", required=True, type=date.fromisoformat)
    ap.add_argument("--end", required=True, type=date.fromisoformat)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hours", type=int, nargs="*", help="only these UTC hours, e.g. --hours 12 (quick tests)")
    ap.add_argument("--symbol-override", nargs="*", default=[],
                    help="venue:SYMBOL=VENUE_SYMBOL, e.g. okx:BTCUSDT=BTC-USDT")
    args = ap.parse_args()
    load_dotenv_if_present()

    override = {}
    for item in args.symbol_override:
        left, right = item.split("=", 1)
        v, s = left.split(":", 1)
        override[(v, s)] = right

    client = Client()
    if not client.api_key:
        logging.warning("No CRYPTOHFTDATA_API_KEY found: running slowly (1 file/s, one worker).")
    m = download_range(args.root, args.venues, args.symbols, args.kinds, args.start, args.end,
                       workers=args.workers, client=client, symbol_override=override, hours=args.hours)
    print(m.group_by("venue", "symbol", "kind", "status").len().sort("venue", "symbol", "kind", "status"))
    errors = m.filter(m["status"] == "error")
    if errors.height:
        print(f"\n{errors.height} errors, first few:")
        print(errors.select("venue", "symbol", "kind", "date", "hour", "detail").head(10))


if __name__ == "__main__":
    main()
