"""Full comparison report: every model against the key baselines, pooled, per
venue and per series, on all rows and on unscheduled rows. Reads only saved
results (no retraining).

Inputs  results/{run}/metrics.json and results/{run}/fold_*/scores.parquet
        (baselines run + model runs), clean events from the bucket.
Outputs docs/results/report/
    scores_by_series.csv  PR-AUC [95% CI], lift, ROC-AUC, and event results
                          (catch rate for all and for >= 5-min events, warning
                          precision, false alarms per series-day, time in
                          warning, lead) per scorer x group x subset
    paired.csv            each model minus each key baseline: PR-AUC difference
                          [95% CI], same rows and same resampled days
    report.md             the headline tables

Example:
    python pipeline/05_report.py --config configs/v2_base.yaml
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from maic import io  # noqa: E402
from maic.calendar import DEFAULT_WINDOWS, scheduled_events  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.evaluate.compare import ap_with_ci, day_blocks, paired_difference  # noqa: E402
from maic.evaluate.metrics import event_metrics  # noqa: E402

MODELS = [f"v2_{m}_{g}{it}" for it in ("", "_rel") for m in ("logreg", "xgboost")
          for g in ("trade", "book", "both")]                 # runs that are missing are skipped
KEY_BASELINES = ["clock", "depth_vs_threshold", "rule:RV_300s:above", "hmm"]
KEYS = ["time", "asset", "fold"]


def load_run(rdir: Path, rename_model: str | None = None) -> tuple[pl.DataFrame, dict]:
    res = json.loads((rdir / "metrics.json").read_text())
    tabs = [pl.read_parquet(p) for p in sorted(rdir.glob("fold_*/scores.parquet"))]
    df = pl.concat(tabs, how="diagonal_relaxed")
    cuts = {}                                                  # (scorer, fold) -> cut
    for f in res["folds"]:
        for name, r in f.get("scores", {}).items():
            cuts[(rename_model if name == "model" and rename_model else name, f["fold"])] = r["cut"]
    if rename_model:
        df = df.select(*KEYS, pl.col("model").alias(rename_model))
    return df, cuts


def warn_column(df: pl.DataFrame, scorer: str, cuts: dict) -> pl.Series:
    cut = df["fold"].map_elements(lambda f: cuts.get((scorer, f), float("inf")), return_dtype=pl.Float64)
    return (df[scorer].fill_nan(None) >= cut).fill_null(False).cast(pl.Float64)


def events_block(df, scorer, cuts, ev, ev_long, horizon) -> dict:
    pred = df.select("time", "asset").with_columns(warn_column(df, scorer, cuts).alias("prob"))
    out = {}
    if ev.height:
        m = event_metrics(pred, ev, horizon, 0.5, 0.0, 60)
        out |= {"n_events": m["n_events"], "event_recall": m["event_recall"],
                "warning_precision": m["warning_precision"], "false_alarms_per_series_day": m["false_alarms_per_day"],
                "pct_time_in_warning": m["pct_time_in_warning"], "lead_median_min": m["lead_median_min"]}
    if ev_long.height:
        ml = event_metrics(pred, ev_long, horizon, 0.5, 0.0, 60)
        out |= {"n_long_events": ml["n_events"], "long_event_recall": ml["event_recall"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--baselines", default="v2_baselines")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "report"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    rroot = Path(args.results)

    base, cuts = load_run(rroot / args.baselines)
    df = base.select(*KEYS, "y_true", "unscheduled", *[b for b in KEY_BASELINES if b in base.columns])
    models = [m for m in (args.models or MODELS) if (rroot / m / "metrics.json").exists()]
    for m in models:
        md, mc = load_run(rroot / m, rename_model=m)
        df = df.join(md, on=KEYS, how="left")
        cuts |= mc
        print(f"[load] {m}: {md.height} rows, matched {df[m].is_not_null().sum()}", flush=True)
    scorers = models + [b for b in KEY_BASELINES if b in df.columns]
    df = df.with_columns(pl.col("asset").str.split(".").list.get(0).alias("venue")).sort("asset", "time")

    assets = df["asset"].unique().to_list()
    evs = []
    for a in assets:
        e = io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{a}.parquet"))
        evs.append(e.filter(~pl.col("start_censored")) if "start_censored" in e.columns else e)
    events = pl.concat(evs, how="diagonal_relaxed")
    windows = cfg.scheduled_windows or DEFAULT_WINDOWS
    events = events.with_columns(pl.Series("scheduled", scheduled_events(events, windows)))
    H = cfg.events.horizon_minutes

    groups = [("all series", None)] + [(v, ("venue", v)) for v in sorted(df["venue"].unique())] \
        + [(a, ("asset", a)) for a in sorted(assets)]
    rows, paired = [], []
    for subset in ("all", "unscheduled"):
        d0 = df if subset == "all" else df.filter(pl.col("unscheduled"))
        e0 = events if subset == "all" else events.filter(~pl.col("scheduled"))
        for gname, flt in groups:
            d = d0 if flt is None else d0.filter(pl.col(flt[0]) == flt[1])
            e = e0 if flt is None else e0.filter(pl.col("asset").str.split(".").list.get(0) == flt[1]) \
                if flt[0] == "venue" else e0.filter(pl.col("asset") == flt[1])
            if d.height == 0:
                continue
            y = d["y_true"].cast(pl.Float64).to_numpy()
            blocks = day_blocks(d["time"])
            base_rate = float(np.nanmean(y))
            for s in scorers:
                x = d[s].cast(pl.Float64).fill_null(np.nan).to_numpy()
                ci = ap_with_ci(x, y, blocks, args.n_boot)
                ok = np.isfinite(x)
                roc = roc_auc_score(y[ok], x[ok]) if ok.any() and len(np.unique(y[ok])) == 2 else np.nan
                r = {"subset": subset, "group": gname, "scorer": s, "rows": d.height, "coverage": round(ok.mean(), 3),
                     "base_rate": round(base_rate, 5), "pr_auc": round(ci["pr_auc"], 4),
                     "pr_auc_ci_low": round(ci["ci_low"], 4), "pr_auc_ci_high": round(ci["ci_high"], 4),
                     "lift": round(ci["pr_auc"] / base_rate, 2) if base_rate else None, "roc_auc": round(float(roc), 4)}
                ev_d = e.filter(pl.col("asset").is_in(d["asset"].unique().to_list()))
                r |= {k: (round(v, 3) if isinstance(v, float) else v) for k, v in
                      events_block(d, s, cuts, ev_d, ev_d.filter(pl.col("duration_s") >= 300), H).items()}
                rows.append(r)
            for m in models:
                for b in [b for b in KEY_BASELINES if b in d.columns]:
                    p = paired_difference(d[m].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                                          d[b].cast(pl.Float64).fill_null(np.nan).to_numpy(), y, blocks, args.n_boot)
                    paired.append({"subset": subset, "group": gname, "model": m, "baseline": b,
                                   "model_pr_auc": round(p["a"], 4), "baseline_pr_auc": round(p["b"], 4),
                                   "diff": round(p["diff"], 4), "ci_low": round(p["ci_low"], 4),
                                   "ci_high": round(p["ci_high"], 4), "share_model_better": round(p["share_a_better"], 3),
                                   "verdict": "better" if p["ci_low"] > 0 else ("worse" if p["ci_high"] < 0 else "unclear")})
            print(f"[ok] {subset} / {gname}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = pl.DataFrame(rows)
    pr = pl.DataFrame(paired)
    sc.write_csv(out / "scores_by_series.csv")
    pr.write_csv(out / "paired.csv")

    def table(d: pl.DataFrame) -> list[str]:
        return ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + \
            ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in d.iter_rows()]

    lines = ["# Models vs baselines (auto-generated by pipeline/05_report.py)", "",
             "PR-AUC with 95% CI from a 1-day block bootstrap. Paired = same rows, same resampled days;",
             "'better' means the whole 95% CI of the difference is above 0.", ""]
    for subset in ("all", "unscheduled"):
        lines += [f"## {subset} rows, all series", ""]
        lines += table(sc.filter((pl.col("subset") == subset) & (pl.col("group") == "all series"))
                       .drop("subset", "group").sort("pr_auc", descending=True))
        lines += ["", f"### paired, {subset} rows, all series", ""]
        lines += table(pr.filter((pl.col("subset") == subset) & (pl.col("group") == "all series"))
                       .drop("subset", "group"))
        lines += ["", f"### verdicts by venue and series ({subset} rows): model vs depth_vs_threshold", ""]
        v = pr.filter((pl.col("subset") == subset) & (pl.col("group") != "all series")
                      & (pl.col("baseline") == "depth_vs_threshold"))
        if v.height:
            lines += table(v.pivot(on="group", index="model", values="verdict"))
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print(f"[ok] report written to {out}")


if __name__ == "__main__":
    main()
