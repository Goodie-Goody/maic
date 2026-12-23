"""Score new minutes with a frozen bundle, log its warnings, and attach outcomes later.

    # each night (or each minute, if --root is kept up to date)
    python pipeline/19_live.py score --bundle frozen/r3.joblib --root data/live --out live
    # once outcomes are known
    python pipeline/19_live.py resolve --bundle frozen/r3.joblib --root data/live --out live
    # after the window in CRASH_ROBUST_DESIGN.md has ended
    python pipeline/19_live.py compare --bundle frozen/r3.joblib --versus frozen/r0.joblib --root data/live \\
        --start 2026-12-14 --end 2027-01-14

--root holds this pipeline's features/ or a local copy of the public Crypto LOB Features (spot/):
    hf download Goooddy/crypto-lob-stream-features --repo-type dataset --include "spot/*" --local-dir data/live
"""

import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic.evaluate.compare import ap_with_ci, day_blocks, paired_difference  # noqa: E402
from maic.live import (SCORES, append_run, find_alarms, load_bundle, outcomes, read_ledger, read_minutes,  # noqa: E402
                       resolve, score_minutes)
from maic.splits import _ts  # noqa: E402

HISTORY = timedelta(days=23)       # 7 days for the stress line, 7 for the normals, 7 for the cut, and margin


def load(a, b, since=None):
    return pl.concat([read_minutes(a.root, s, since) for s in a.assets or b["config"].assets], how="diagonal_relaxed")


def score(a, b):
    f = load(a, b)
    f = f.filter(pl.col("time") > f["time"].max() - HISTORY)
    s = score_minutes(b, f)
    out = Path(a.out)
    col = a.score
    if col not in s.columns:
        sys.exit(f"this bundle has no {col} score")
    run = append_run(out / "ledger.jsonl", b["id"], col, s, find_alarms(b, s, col, a.budget))
    p = out / "scores" / b["id"] / f"{s['time'].max():%Y%m%dT%H%M}.parquet"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        s.write_parquet(p)
    print(f"{s.height:,} minutes to {s['time'].max()}: {run['new_alarms']} new alarms, "
          f"{run['revised_ignored']} ignored in minutes already covered")


def do_resolve(a, b):
    led = [r for r in read_ledger(Path(a.out) / "ledger.jsonl") if r["bundle"] == b["id"]]
    r = resolve(led, load(a, b), b["config"])
    if r.is_empty():
        print("no alarms logged")
        return
    r.write_csv(Path(a.out) / f"outcomes_{b['id']}.csv")
    print(r.group_by("score", "late", "outcome").len().sort("score", "late", "outcome"))


def compare(a, b):
    v = load_bundle(a.versus)
    f = load(a, b)
    s = score_minutes(b, f).join(score_minutes(v, f).select("asset", "time", pl.col("model").alias("versus")),
                                 on=["asset", "time"])
    s = s.filter((pl.col("time") >= _ts(a.start)) & (pl.col("time") < _ts(a.end)) & pl.col("eligible"))
    cfg = b["config"]
    s = outcomes(s, f, cfg.events, cfg.features.bar_seconds).filter(pl.col("outcome").is_in(["event", "false"]))
    if s.is_empty():
        sys.exit("no judged minutes in this window")
    y = (s["outcome"] == "event").cast(pl.Float64).to_numpy()
    blocks = day_blocks(s["time"])
    x = {c: s[c].fill_null(np.nan).to_numpy() for c in ("model", "versus", "depth_rule")}
    print(f"{s.height:,} minutes, base rate {y.mean():.4f}")
    for c in x:
        print(f"  {c:10}", {k: round(z, 4) for k, z in ap_with_ci(x[c], y, blocks, 1000).items()})
    for c in ("versus", "depth_rule"):
        d = paired_difference(x["model"], x[c], y, blocks, 1000)
        verdict = "holds" if d["ci_low"] > 0 else "reversed" if d["ci_high"] < 0 else \
            "weaker" if d["diff"] > 0 else "does not hold"
        print(f"  model - {c}: {d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] {verdict}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["score", "resolve", "compare"])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="live")
    ap.add_argument("--assets", nargs="*")
    ap.add_argument("--score", default="model", choices=SCORES[:1] + SCORES[2:])
    ap.add_argument("--budget", type=float, default=1.0)
    ap.add_argument("--versus")
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    if a.step == "compare" and not (a.versus and a.start and a.end):
        ap.error("compare needs --versus, --start and --end")
    {"score": score, "resolve": do_resolve, "compare": compare}[a.step](a, load_bundle(a.bundle))
