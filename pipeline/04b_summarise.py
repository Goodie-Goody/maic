"""Summarise one experiment's results into docs/results/{name}/.

    summary.csv   one row per fold x scorer x subset (all / unscheduled)
    pooled.csv    all test months together: PR-AUC with a 1-day block-bootstrap CI,
                  ROC-AUC, lift over the base rate, mean event metrics over folds
    summary.md    the pooled table in words

Example:
    python pipeline/04b_summarise.py --name v2_baselines
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from maic.evaluate.bootstrap import block_bootstrap  # noqa: E402

EV_KEYS = ["event_recall", "warning_precision", "false_alarms_per_day", "pct_time_in_warning",
           "lead_median_min"]


def _nanmean(fm: pl.DataFrame, k: str):
    """Mean over folds, skipping folds where the metric is undefined (e.g. no warnings)."""
    if fm.height == 0:
        return None
    v = fm[k].cast(pl.Float64).fill_null(np.nan).to_numpy()
    return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None


def ap(df: pl.DataFrame, col: str) -> float:
    d = df.drop_nulls(col).filter(pl.col(col).is_not_nan())
    y = d["y_true"].to_numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, d[col].to_numpy()))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--name", required=True)
    ap_.add_argument("--results", default=str(ROOT / "results"))
    ap_.add_argument("--n-boot", type=int, default=100)
    ap_.add_argument("--out", default=None, help="default: docs/results/{name}")
    args = ap_.parse_args()
    rdir = Path(args.results) / args.name
    res = json.loads((rdir / "metrics.json").read_text())
    out = Path(args.out) if args.out else ROOT / "docs" / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)

    # recall with at least k minutes of notice; results saved before 18 Dec 2026 do not have it
    events = [r.get(f"events_{sub}", {}) for f in res["folds"] for r in f.get("scores", {}).values()
              for sub in ("all", "unscheduled")]
    ev_keys = EV_KEYS + list(dict.fromkeys(k for e in events for k in e if k.startswith("event_recall_at_")))

    rows = []
    for f in res["folds"]:
        if "skipped" in f:
            continue
        for name, r in f["scores"].items():
            for sub in ("all", "unscheduled"):
                m = r[sub]
                row = {"fold": f["fold"], "test_month": f["test_start"][:7], "scorer": name, "subset": sub,
                       "rows": m["n"], "base_rate": m["base_rate"], "pr_auc": m["pr_auc"],
                       "roc_auc": m["roc_auc"], "precision": m["precision"], "recall": m["recall"]}
                ev = r.get(f"events_{sub}", {})
                row |= {k: ev.get(k) for k in ev_keys} | {"n_events": ev.get("n_events")}
                rows.append(row)
    summ = pl.DataFrame(rows, infer_schema_length=None)      # a column may start with many empty rows
    summ.write_csv(out / "summary.csv")

    scores = pl.concat([pl.read_parquet(p) for p in sorted(rdir.glob("fold_*/scores.parquet"))],
                       how="diagonal_relaxed")
    scorers = [c for c in scores.columns if c not in {"time", "asset", "y_true", "unscheduled", "fold"}]
    pooled = []
    for sub in ("all", "unscheduled"):
        d = scores if sub == "all" else scores.filter(pl.col("unscheduled"))
        base = float(d["y_true"].mean())
        for s in scorers:
            bt = block_bootstrap(d.select("time", "y_true", s), lambda x, s=s: ap(x, s),
                                 block_minutes=1440, n_boot=args.n_boot)
            dd = d.drop_nulls(s).filter(pl.col(s).is_not_nan())
            roc = float(roc_auc_score(dd["y_true"], dd[s])) if dd["y_true"].n_unique() == 2 else float("nan")
            fm = summ.filter((pl.col("scorer") == s) & (pl.col("subset") == sub))
            pooled.append({"subset": sub, "scorer": s, "rows": d.height, "base_rate": round(base, 5),
                           "pr_auc": round(bt["estimate"], 4), "pr_auc_ci_low": round(bt["ci_low"], 4),
                           "pr_auc_ci_high": round(bt["ci_high"], 4),
                           "lift": round(bt["estimate"] / base, 2) if base else None,
                           "roc_auc": round(roc, 4), "coverage": round(dd.height / d.height, 3)}
                          | {k: _nanmean(fm, k) for k in ev_keys})
            print(f"{sub:12s} {s:28s} PR-AUC {bt['estimate']:.4f} [{bt['ci_low']:.4f}, {bt['ci_high']:.4f}]",
                  flush=True)
    pooled = pl.DataFrame(pooled).sort("subset", "pr_auc", descending=[False, True])
    pooled.write_csv(out / "pooled.csv")

    lines = [f"# {args.name}: pooled over all test months", "",
             "PR-AUC with 95% CI from a 1-day block bootstrap; lift = PR-AUC / base rate;",
             "event columns are means over folds (warning = score above a cut chosen on training data).", ""]
    for sub in ("all", "unscheduled"):
        p = pooled.filter(pl.col("subset") == sub).drop("subset")
        lines += [f"## {sub} rows", "", "| " + " | ".join(p.columns) + " |", "|" + "---|" * len(p.columns)]
        lines += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in p.iter_rows()]
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    print(f"[ok] written to {out}")


if __name__ == "__main__":
    main()
