"""Make an interactive HTML page to LOOK at downloaded raw data.

    python pipeline/05_explore.py --root data/test --date 2026-10-01 --hours 12
    # then open reports/explore_2026-10-01_12.html in your browser

Several hours: --hours 12 13 14 (keep it to a few; each hour has 3,600 points per line).
Needs plotly:  pip install -e ".[viz]"
"""

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.explore import build_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--date", required=True, type=date.fromisoformat)
    ap.add_argument("--hours", type=int, nargs="+", required=True)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--venues", nargs="+", default=["binance", "bybit", "okx"])
    ap.add_argument("--out", help="output .html path")
    args = ap.parse_args()
    out = args.out or f"reports/explore_{args.date}_{'-'.join(f'{h:02d}' for h in args.hours)}.html"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    print("written:", build_report(args.root, args.date, sorted(args.hours), args.symbols, args.venues, out))


if __name__ == "__main__":
    main()
