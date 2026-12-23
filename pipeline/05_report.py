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
    budget.csv            every scorer at the SAME alarm budget (1% / 2% / 5% of
                          minutes in warning, cut set per test month): events
                          caught (all and >= 5 min), warning precision, false
                          alarms per series-day, lead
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
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

MODELS = [f"v2_{m}_{g}{it}" for it in ("", "_rel") for m in ("logreg", "xgboost")
          for g in ("trade", "book", "both")] + ["v2_lstm_both_rel"]   # runs that are missing are skipped
KEY_BASELINES = ["clock", "depth_vs_threshold", "rule:RV_300s:above", "hmm"]
PAIRED_BASELINES = ["depth_vs_threshold", "clock"]     # the two bars to beat (unscheduled / all rows)
KEYS = ["time", "asset", "fold"]
BUDGETS = [1.0, 2.0, 5.0]          # % of minutes in warning
G: dict = {}                       # shared with the worker threads


def load_run(rdir: Path, rename_model: str | None = None) -> tuple[pl.DataFrame, dict]:
    res = json.loads((rdir / "metrics.json").read_text())
    tabs = [pl.read_parquet(p) for p in sorted(rdir.glob("fold_*/scores.parquet"))]
    df = pl.concat(tabs, how="diagonal_relaxed")
    cuts = {}                                                  # (scorer, fold) -> cut
    for f in res["folds"]:
        for name, r in f.get("scores", {}).items():
            new = {"model": rename_model, "model_or_rule": f"{rename_model}+rule"}.get(name, name) if rename_model else name
            cuts[(new, f["fold"])] = r["cut"]
    if rename_model:
        both = [pl.col("model_or_rule").alias(f"{rename_model}+rule")] if "model_or_rule" in df.columns else []
        df = df.select(*KEYS, pl.col("model").alias(rename_model), *both)
    return df, cuts


def warn_column(df: pl.DataFrame, scorer: str, cuts: dict) -> pl.Series:
    folds = df["fold"].unique().to_list()
    cut = df["fold"].replace_strict({f: cuts.get((scorer, f), float("inf")) for f in folds},
                                    return_dtype=pl.Float64)
    return (df[scorer].fill_nan(None) >= cut).fill_null(False).cast(pl.Float64)


def events_block(df, scorer, cuts, ev, ev_long, horizon) -> dict:
    pred = df.select("time", "asset").with_columns(warn_column(df, scorer, cuts).alias("prob"))
    out = {}
    if ev.height:
        m = event_metrics(pred, ev, horizon, 0.5, G['min_minutes'], G['bar_seconds'])
        out |= {"n_events": m["n_events"], "event_recall": m["event_recall"],
                "warning_precision": m["warning_precision"], "false_alarms_per_series_day": m["false_alarms_per_day"],
                "pct_time_in_warning": m["pct_time_in_warning"], "lead_median_min": m["lead_median_min"]}
        # share of events caught at least k minutes ahead
        out |= {k: v for k, v in m.items() if k.startswith("event_recall_at_")}
    if ev_long.height:
        ml = event_metrics(pred, ev_long, horizon, 0.5, G['min_minutes'], G['bar_seconds'])
        out |= {"n_long_events": ml["n_events"], "long_event_recall": ml["event_recall"]}
    return out


def budget_warn(d: pl.DataFrame, scorer: str, pct: float) -> pl.Series:
    """Warn on the top ``pct``% of minutes, cut set separately in each test month."""
    x = d[scorer].cast(pl.Float64).fill_nan(None)
    # exact budget: the top pct% of scored minutes in each month; ties broken at random
    # (scores like the clock repeat the same value for many minutes)
    r = d.select(
        (pl.col(scorer).cast(pl.Float64).fill_nan(None).rank("random", descending=True, seed=0).over("fold")
         <= (pl.col(scorer).cast(pl.Float64).fill_nan(None).count().over("fold") * pct / 100).ceil())
        .fill_null(False).alias("w"))["w"]
    return r.cast(pl.Float64)


def evaluate_group(task):
    subset, (gname, flt) = task
    df, events, scorers, models = G["df"], G["events"], G["scorers"], G["models"]
    cuts, H, n_boot = G["cuts"], G["H"], G["n_boot"]
    d = df if subset == "all" else df.filter(pl.col("unscheduled"))
    e = events if subset == "all" else events.filter(~pl.col("scheduled"))
    if flt is not None:
        d = d.filter(pl.col(flt[0]) == flt[1])
        e = e.filter(pl.col("asset").str.split(".").list.get(0) == flt[1]) if flt[0] == "venue" \
            else e.filter(pl.col("asset") == flt[1])
    if d.height == 0:
        return [], [], []
    e = e.filter(pl.col("asset").is_in(d["asset"].unique().to_list()))
    e_long = e.filter(pl.col("duration_s") >= 300)
    y = d["y_true"].cast(pl.Float64).to_numpy()
    blocks = day_blocks(d["time"], G.get("block_minutes", 1440))
    base_rate = float(np.nanmean(y))
    rows, paired, budget = [], [], []
    for s in scorers:
        x = d[s].cast(pl.Float64).fill_null(np.nan).to_numpy()
        ci = ap_with_ci(x, y, blocks, n_boot)
        ok = np.isfinite(x)
        roc = roc_auc_score(y[ok], x[ok]) if ok.any() and len(np.unique(y[ok])) == 2 else np.nan
        r = {"subset": subset, "group": gname, "scorer": s, "rows": d.height, "coverage": round(ok.mean(), 3),
             "base_rate": round(base_rate, 5), "pr_auc": round(ci["pr_auc"], 4),
             "pr_auc_ci_low": round(ci["ci_low"], 4), "pr_auc_ci_high": round(ci["ci_high"], 4),
             "lift": round(ci["pr_auc"] / base_rate, 2) if base_rate else None, "roc_auc": round(float(roc), 4)}
        r |= {k: (round(v, 3) if isinstance(v, float) else v) for k, v in
              events_block(d, s, cuts, e, e_long, H).items()}
        rows.append(r)
        for pct in BUDGETS:
            pred = d.select("time", "asset").with_columns(budget_warn(d, s, pct).alias("prob"))
            m = event_metrics(pred, e, H, 0.5, G['min_minutes'], G['bar_seconds']) if e.height else {}
            ml = event_metrics(pred, e_long, H, 0.5, G['min_minutes'], G['bar_seconds']) if e_long.height else {}
            budget.append({"subset": subset, "group": gname, "scorer": s, "budget_pct": pct,
                           "pct_time_in_warning": round(float(pred["prob"].mean() * 100), 2),
                           "event_recall": round(m.get("event_recall", np.nan), 3),
                           "long_event_recall": round(ml.get("event_recall", np.nan), 3),
                           "warning_precision": round(m.get("warning_precision", np.nan), 3),
                           "false_alarms_per_series_day": round(m.get("false_alarms_per_day", np.nan), 2),
                           "lead_median_min": round(m.get("lead_median_min", np.nan), 1)})
    for m_ in models:
        for b in [b for b in [*PAIRED_BASELINES, *G.get("against", [])] if b in d.columns and b != m_]:
            p = paired_difference(d[m_].cast(pl.Float64).fill_null(np.nan).to_numpy(),
                                  d[b].cast(pl.Float64).fill_null(np.nan).to_numpy(), y, blocks, n_boot)
            paired.append({"subset": subset, "group": gname, "model": m_, "baseline": b,
                           "model_pr_auc": round(p["a"], 4), "baseline_pr_auc": round(p["b"], 4),
                           "diff": round(p["diff"], 4), "ci_low": round(p["ci_low"], 4),
                           "ci_high": round(p["ci_high"], 4), "share_model_better": round(p["share_a_better"], 3),
                           "verdict": "better" if p["ci_low"] > 0 else ("worse" if p["ci_high"] < 0 else "unclear")})
    return rows, paired, budget


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--baselines", default="v2_baselines")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--against", nargs="*", default=[], help="also pair every model with these runs")
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--block-minutes", type=int, default=1440,
                    help="bootstrap block length (default one day); 360 and 4320 for the sensitivity check")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "report"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    rroot = Path(args.results)

    base, cuts = load_run(rroot / args.baselines)
    df = base.select(*KEYS, "y_true", "unscheduled", *[b for b in KEY_BASELINES if b in base.columns])
    models = [m for m in (args.models or MODELS) if (rroot / m / "metrics.json").exists()]
    combined = []                                     # "model or depth rule" scores, where a run has them
    for m in models:
        md, mc = load_run(rroot / m, rename_model=m)
        df = df.join(md, on=KEYS, how="left")
        cuts |= mc
        combined += [f"{m}+rule"] if f"{m}+rule" in md.columns else []
        print(f"[load] {m}: {md.height} rows, matched {df[m].is_not_null().sum()}", flush=True)
    models += combined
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
    G.update(df=df, events=events, scorers=scorers, models=models, cuts=cuts, H=H, n_boot=args.n_boot,
             block_minutes=args.block_minutes, against=args.against, min_minutes=cfg.warning_min_minutes,
             bar_seconds=cfg.features.bar_seconds)
    tasks = [(subset, g) for subset in ("all", "unscheduled") for g in groups]
    rows, paired, budget = [], [], []
    with ThreadPoolExecutor(args.workers) as ex:      # threads: polars and numpy release the GIL; fork + polars can hang
        for r, p, b in ex.map(evaluate_group, tasks):
            rows += r
            paired += p
            budget += b
            if r:
                print(f"[ok] {r[0]['subset']} / {r[0]['group']}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sc = pl.DataFrame(rows)
    pr = pl.DataFrame(paired)
    sc.write_csv(out / "scores_by_series.csv")
    pr.write_csv(out / "paired.csv")
    bu = pl.DataFrame(budget)
    bu.write_csv(out / "budget.csv")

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
        lines += ["", f"### same alarm budget, {subset} rows, all series (events caught / warning precision / false alarms per series-day)", ""]
        bt = bu.filter((pl.col("subset") == subset) & (pl.col("group") == "all series"))
        if bt.height:
            bt = bt.with_columns(pl.format("{} / {} / {}", pl.col("event_recall").round(2),
                                           pl.col("warning_precision").round(3),
                                           pl.col("false_alarms_per_series_day").round(1)).alias("cell"))
            lines += table(bt.pivot(on="budget_pct", index="scorer", values="cell"))
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] report written to {out}")


if __name__ == "__main__":
    main()
