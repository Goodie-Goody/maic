"""Stage 1b: data-quality report on downloaded raw files (Trello Step 4).

    python pipeline/01b_quality_report.py --root gs://YOUR_BUCKET/maic_v2 \\
        --start 2026-10-01 --end 2026-10-14 --out reports/quality_2026-10

Writes one CSV per venue/coin (one row per hour) plus summary.json, and
prints the summary. Share summary.json (and the CSVs if something looks off).
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maic.data.quality import quality_report, summarize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--venues", nargs="+", default=["binance", "bybit", "okx"])
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--start", required=True, type=date.fromisoformat)
    ap.add_argument("--end", required=True, type=date.fromisoformat)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for v in args.venues:
        for s in args.symbols:
            rep = quality_report(args.root, v, s, args.start, args.end)
            rep.write_csv(out / f"{v}.{s}.csv")
            summary[f"{v}.{s}"] = summarize(rep)
            print(f"{v}.{s}: {summary[f'{v}.{s}']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
