"""Case study (illustration only): what the warnings did around a market crash.

Default window: 10 Oct 2025 18:00 to 11 Oct 2025 06:00 UTC (the 10 Oct 2025 crash),
Binance + Bybit, BTC / ETH / SOL. Uses only saved results: the test-month
predictions of the frozen models and the baselines, with each run's own
warning cut for that month (chosen on training data).

Per series, one panel with: mid price; depth within 2 bps and its stress line
(log scale); stress events (shaded); and a warning strip for the frozen
XGBoost, the frozen logistic regression and the state rule.

Output: docs/results/case_study/<name>/ (figure.png, window.csv, events.csv, summary.md)

Example:
    python pipeline/08_case_study.py --config configs/v2_base.yaml
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402

RUNS = {"XGBoost": ("v2_xgboost_both_rel", "model"), "Logistic": ("v2_logreg_both_rel", "model"),
        "State rule": ("v2_baselines", "depth_vs_threshold")}


def fold_for(rdir: Path, t: datetime) -> tuple[int, dict]:
    res = json.loads((rdir / "metrics.json").read_text())
    for f in res["folds"]:
        if "skipped" in f:
            continue
        start = datetime.fromisoformat(f["test_start"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if start <= t < start + timedelta(days=31) and start.month == t.month:
            return f["fold"], f
    raise ValueError(f"no test fold covers {t} in {rdir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--start", default="2025-10-10T18:00:00+00:00")
    ap.add_argument("--end", default="2025-10-11T06:00:00+00:00")
    ap.add_argument("--name", default="crash_2025_10_10")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    t0, t1 = datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    ym = t0.strftime("%Y-%m")
    out = ROOT / "docs" / "results" / "case_study" / args.name
    out.mkdir(parents=True, exist_ok=True)
    series = [a for a in cfg.assets if a.split(".")[0] not in set(cfg.holdout_venues or [])]
    win = lambda df: df.filter((pl.col("time") > t0) & (pl.col("time") <= t1))  # noqa: E731

    # warnings: each run's scores for the test month, its cut for that month
    warn = None
    for label, (run, col) in RUNS.items():
        rdir = Path(args.results) / run
        fold, info = fold_for(rdir, t0)
        cut = info["scores"][col]["cut"]
        sc = pl.read_parquet(rdir / f"fold_{fold}" / "scores.parquet").select("time", "asset", col)
        sc = win(sc).with_columns((pl.col(col) >= cut).alias(label)).drop(col)
        warn = sc if warn is None else warn.join(sc, on=["time", "asset"], how="full", coalesce=True)

    frames, evs = [], []
    for a in series:
        f = io.read_parquet(io.join(cfg.data_root, cfg.features_dir, a, f"{ym}.parquet"),
                            columns=["time", "mid_last", "book_depth_2bps_min"])
        lab = io.read_parquet(io.join(cfg.data_root, cfg.labels_dir, a, f"{ym}.parquet"),
                              columns=["time", "threshold", "known"])
        d = win(f.join(lab, on="time", how="left")).with_columns(pl.lit(a).alias("asset"))
        frames.append(d)
        e = io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{a}.parquet"))
        evs.append(e.filter((pl.col("start") > t0) & (pl.col("start") <= t1)))
    df = pl.concat(frames).join(warn, on=["time", "asset"], how="left").sort("asset", "time")
    events = pl.concat(evs, how="diagonal_relaxed").sort("asset", "start")
    df.write_csv(out / "window.csv")
    events.write_csv(out / "events.csv")

    # did a warning come in the 30 minutes before each event? (lead in minutes)
    H = cfg.events.horizon_minutes
    rows = []
    for e in events.iter_rows(named=True):
        r = {"asset": e["asset"], "start": e["start"], "minutes": e["duration_s"] / 60,
             "clean": not e.get("start_censored", False)}
        before = df.filter((pl.col("asset") == e["asset"]) & (pl.col("time") >= e["start"] - timedelta(minutes=H))
                           & (pl.col("time") < e["start"]))
        for label in RUNS:
            hit = before.filter(pl.col(label).fill_null(False))
            r[label] = round((e["start"] - hit["time"].min()).total_seconds() / 60) if hit.height else None
        rows.append(r)
    lines = [f"# Case study: {args.name} ({t0:%d %b %Y %H:%M} to {t1:%d %b %Y %H:%M} UTC)", "",
             "Illustration only. Warnings use each run's cut for this test month (chosen on training data).",
             f"Cells: minutes of warning before the event started (empty = no warning in the {H} min before).", "",
             "| series | event start (UTC) | lasted (min) | clean | " + " | ".join(RUNS) + " |",
             "|" + "---|" * (4 + len(RUNS))]
    for r in rows:
        lines.append(f"| {r['asset']} | {r['start']:%d %b %H:%M} | {r['minutes']:.0f} | {r['clean']} | "
                     + " | ".join("" if r[k] is None else str(r[k]) for k in RUNS) + " |")
    caught = {k: sum(r[k] is not None for r in rows) for k in RUNS}
    lines += ["", f"Events: {len(rows)}; warned in time: " + ", ".join(f"{k} {v}" for k, v in caught.items()), ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: pip install matplotlib, then rerun for the figure")
        return
    n = len(series)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3.0 * n), sharex=True)
    colors = {"XGBoost": "#2a6f97", "Logistic": "#7a9e7e", "State rule": "#b56576"}
    for ax, a in zip(axes, series):
        d = df.filter(pl.col("asset") == a)
        t = d["time"].dt.replace_time_zone(None).to_numpy()
        ax.plot(t, d["book_depth_2bps_min"].to_numpy(), color="#333333", lw=0.8, label="depth within 2 bps (USDT)")
        ax.plot(t, d["threshold"].to_numpy(), color="#d62828", lw=0.8, ls="--", label="stress line")
        ax.set_yscale("log")
        ax.set_ylabel(a, fontsize=9)
        for e in events.filter(pl.col("asset") == a).iter_rows(named=True):
            s = e["start"].replace(tzinfo=None)
            ax.axvspan(s, s + timedelta(seconds=e["duration_s"]), color="#d62828", alpha=0.15, lw=0)
        ymin = ax.get_ylim()[0]
        for k, label in enumerate(RUNS):
            on = d[label].fill_null(False).to_numpy()
            ax.scatter(t[on], [ymin * (1.25 ** (k + 1))] * int(on.sum()), s=4, color=colors[label],
                       label=f"{label} warning" if a == series[0] else None)
        p = ax.twinx()
        p.plot(t, d["mid_last"].to_numpy(), color="#999999", lw=0.6)
        p.set_ylabel("price", fontsize=8, color="#999999")
        p.tick_params(axis="y", labelsize=7, colors="#999999")
    axes[0].legend(loc="upper right", fontsize=7, ncol=3)
    axes[-1].set_xlabel("UTC")
    fig.suptitle(f"{args.name}: depth, stress events (shaded) and warnings", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figure.png", dpi=130)
    print(f"[ok] figure: {out / 'figure.png'}")


if __name__ == "__main__":
    main()
