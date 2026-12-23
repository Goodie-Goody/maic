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
# what is drawn (overridable for Part B, where the measure is trading activity, not depth)
TXT = {"measure": "book_depth_2bps_min", "price": "mid_last", "ylabel": "depth\n(USDT)",
       "measure_label": "depth within 2 bps of the price",
       "line_label": "stress line (past 7 days, 1st percentile)",
       "scope": "Binance and Bybit spot, test month, frozen models", "gap_label": "book not valid / unknown"}


def fold_for(rdir: Path, t: datetime) -> tuple[int, dict]:
    """The test fold whose period contains t: the latest test start at or before t (monthly or
    quarterly folds; test periods follow each other)."""
    res = json.loads((rdir / "metrics.json").read_text())
    best = None
    for f in res["folds"]:
        if "skipped" in f:
            continue
        start = datetime.fromisoformat(f["test_start"])
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if start <= t and (best is None or start > best[0]):
            best = (start, f)
    if best is None:
        raise ValueError(f"no test fold covers {t} in {rdir}")
    return best[1]["fold"], best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--start", default="2025-10-10T18:00:00+00:00")
    ap.add_argument("--end", default="2025-10-11T06:00:00+00:00")
    ap.add_argument("--name", default="crash_2025_10_10")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--runs", help='label=run:column,... e.g. "XGBoost=pb_xgboost:model,State rule=pb_baselines:depth_vs_threshold"')
    ap.add_argument("--price-col", default=TXT["price"])
    ap.add_argument("--measure-col", default=TXT["measure"])
    ap.add_argument("--ylabel", default=TXT["ylabel"])
    ap.add_argument("--measure-label", default=TXT["measure_label"])
    ap.add_argument("--line-label", default=TXT["line_label"])
    ap.add_argument("--scope", default=TXT["scope"])
    ap.add_argument("--ncols", type=int, default=2, help="figure columns (venues side by side)")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figure from the saved window.csv / events.csv only (no data access)")
    ap.add_argument("--recount", action="store_true",
                    help="rewrite summary.md from the saved window.csv / events.csv only (no data access)")
    ap.add_argument("--gap-label", default=TXT["gap_label"])
    args = ap.parse_args()
    if args.runs:
        RUNS.clear()
        for part in args.runs.split(","):
            label, spec = part.split("=")
            run, col = spec.split(":")
            RUNS[label.strip()] = (run.strip(), col.strip())
    TXT.update(measure=args.measure_col, price=args.price_col, ylabel=args.ylabel.replace("\\n", "\n"),
               measure_label=args.measure_label, line_label=args.line_label, scope=args.scope,
               gap_label=args.gap_label)
    cfg = load_config(args.config)
    t0, t1 = datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    ym = t0.strftime("%Y-%m")
    out = ROOT / "docs" / "results" / "case_study" / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.replot or args.recount:
        tcols = {"time": pl.Datetime("us", "UTC")}
        df = pl.read_csv(out / "window.csv", try_parse_dates=True).with_columns(
            pl.col("time").cast(pl.Datetime("us", "UTC")))
        events = pl.read_csv(out / "events.csv", try_parse_dates=True).with_columns(
            pl.col("start").cast(pl.Datetime("us", "UTC")))
        if args.recount:
            summarise(df, events, [c for c in df.columns if c not in WINDOW_COLUMNS], cfg, args.name, t0, t1, out)
            return
        series = [a for a in cfg.assets if a in set(df["asset"].unique())]
        plot(df, events, series, args.name, t0, t1, out / "figure.png", args.ncols)
        return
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
        from_labels = TXT["measure"] == "measure"          # Part B: the target's measure lives in the labels
        fcols = ["time", TXT["price"]] + ([] if from_labels else [TXT["measure"]])
        f = io.read_parquet(io.join(cfg.data_root, cfg.features_dir, a, f"{ym}.parquet"), columns=fcols)
        lab = io.read_parquet(io.join(cfg.data_root, cfg.labels_dir, a, f"{ym}.parquet"),
                              columns=["time", "threshold", "known"] + (["measure"] if from_labels else []))
        f = f.rename({TXT["price"]: "mid_last"} | ({} if from_labels else {TXT["measure"]: "book_depth_2bps_min"}))
        if from_labels:
            lab = lab.rename({"measure": "book_depth_2bps_min"})
        d = win(f.join(lab, on="time", how="left")).with_columns(pl.lit(a).alias("asset"))
        frames.append(d)
        e = io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{a}.parquet"))
        evs.append(e.filter((pl.col("start") > t0) & (pl.col("start") <= t1)))
    df = pl.concat(frames).join(warn, on=["time", "asset"], how="left").sort("asset", "time")
    events = pl.concat(evs, how="diagonal_relaxed").sort("asset", "start")
    df.write_csv(out / "window.csv")
    events.write_csv(out / "events.csv")

    summarise(df, events, list(RUNS), cfg, args.name, t0, t1, out)
    plot(df, events, series, args.name, t0, t1, out / "figure.png", args.ncols)


WINDOW_COLUMNS = {"time", "mid_last", "book_depth_2bps_min", "threshold", "known", "asset"}


def warned_lead(d: pl.DataFrame, label: str, start: datetime, horizon: float, hold: float) -> int | None:
    """Minutes between the start and the first minute, in the ``horizon`` before it, at which the
    warning had held for ``hold`` minutes (the paper's rule). It may have begun before the horizon.
    ``d``: one series, 1-minute rows. None = no such warning."""
    on = set(d.filter(pl.col(label).fill_null(False))["time"].to_list())
    for k in range(int(horizon), 0, -1):
        t = start - timedelta(minutes=k)
        if all(t - timedelta(minutes=j) in on for j in range(max(1, int(hold)))):
            return k
    return None


def summarise(df, events, labels, cfg, name, t0, t1, out: Path) -> None:
    H, hold = cfg.events.horizon_minutes, cfg.warning_min_minutes
    rows = []
    for e in events.iter_rows(named=True):
        d = df.filter(pl.col("asset") == e["asset"])
        rows.append({"asset": e["asset"], "start": e["start"], "minutes": e["duration_s"] / 60,
                     "clean": not e.get("start_censored", False),
                     # the window must hold every minute the rule looks at
                     "judged": e["start"] - timedelta(minutes=H + max(1, int(hold)) - 1) > t0,
                     **{x: warned_lead(d, x, e["start"], H, hold) for x in labels}})
    lines = [f"# Case study: {name} ({t0:%d %b %Y %H:%M} to {t1:%d %b %Y %H:%M} UTC)", "",
             "Illustration only. Warnings use each run's cut for this test month (chosen on training data).",
             f"Cells: minutes of warning before the event started (empty = no warning that had held for {hold:g} minutes",
             f"at any point in the {H} min before; it may have begun earlier;",
             "n/a = the event starts too early in this window to tell; not counted).", "",
             "| series | event start (UTC) | lasted (min) | clean | " + " | ".join(labels) + " |",
             "|" + "---|" * (4 + len(labels))]
    for r in rows:
        lines.append(f"| {r['asset']} | {r['start']:%d %b %H:%M} | {r['minutes']:.0f} | {r['clean']} | "
                     + " | ".join("n/a" if not r["judged"] else "" if r[k] is None else str(r[k]) for k in labels) + " |")
    judged = [r for r in rows if r["judged"]]
    caught = {k: sum(r[k] is not None for r in judged) for k in labels}
    lines += ["", f"Events: {len(judged)}; warned in time: " + ", ".join(f"{k} {v}" for k, v in caught.items()), ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def runs_of(t, on):
    """(start, width) of consecutive True minutes, for broken_barh."""
    import numpy as np
    out, n, i = [], len(on), 0
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1] and (t[j + 1] - t[j]) <= np.timedelta64(61, "s"):
                j += 1
            out.append((t[i] - np.timedelta64(60, "s"), np.timedelta64(60, "s") * (j - i + 1)))
            i = j + 1
        else:
            i += 1
    return out


def plot(df, events, series, name, t0, t1, path, ncols=1):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
    except ImportError:
        print("matplotlib not installed: pip install matplotlib, then rerun for the figure")
        return
    # Okabe-Ito palette (colour-blind safe). Calm by default: data in dark grey; colour only
    # for what needs attention (stress = vermillion) and the three warning signals.
    colors = {"XGBoost": "#0072B2", "Logistic": "#009E73", "State rule": "#E69F00"}
    ev_color, gap_color, line_color, ink = "#D55E00", "#BBBBBB", "#D55E00", "#333333"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": "#555555",
                         "ytick.color": "#555555", "axes.edgecolor": "#999999"})
    n = len(series)
    nc = max(1, min(ncols, n))
    nr = -(-n // nc)                                     # rows per column
    fig = plt.figure(figsize=(5.6 * nc + 0.6, 2.7 * nr + 1.3))
    gs = fig.add_gridspec(2 * nr, nc, height_ratios=[3, 1.15] * nr, hspace=0.1, wspace=0.28)
    axes, first = [], None
    for k, a in enumerate(series):
        d = df.filter(pl.col("asset") == a).sort("time")
        t = d["time"].dt.replace_time_zone(None).to_numpy()
        row, col = k % nr, k // nr                        # fill a column (one venue) before the next
        ax = fig.add_subplot(gs[2 * row, col], sharex=first)
        first = first or ax
        st = fig.add_subplot(gs[2 * row + 1, col], sharex=ax)
        axes += [ax, st]
        for e in events.filter(pl.col("asset") == a).iter_rows(named=True):
            s0 = e["start"].replace(tzinfo=None)
            for axx in (ax, st):
                axx.axvspan(s0, s0 + timedelta(seconds=e["duration_s"]), color=ev_color, alpha=0.18, lw=0, zorder=0)
        depth = d["book_depth_2bps_min"].to_numpy().astype(float)
        depth = np.where(depth > 0, depth, np.nan)
        ax.plot(t, depth, color=ink, lw=0.8, zorder=3)
        ax.plot(t, d["threshold"].to_numpy(), color=line_color, lw=1.2, ls=(0, (4, 2)), zorder=4)
        ax.set_yscale("log")
        ax.set_ylabel(TXT["ylabel"], fontsize=8.5)
        ax.tick_params(labelsize=8, labelbottom=False)
        ax.grid(axis="y", color="#EEEEEE", lw=0.6)
        ax.text(0.005, 0.95, a.replace(".", "  ").replace("USDT", "/USDT"), transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
        # warning strip: one row per scorer, plus minutes with no valid book
        labels = list(RUNS)
        for r, label in enumerate(labels):
            on = d[label].fill_null(False).to_numpy()
            st.broken_barh(runs_of(t, on), (len(labels) - r - 0.4, 0.8), color=colors[label], lw=0)
        known = d["known"].fill_null(False).to_numpy()
        st.broken_barh(runs_of(t, ~known), (-0.4, 0.8), color=gap_color, lw=0)
        st.set_yticks(range(len(labels) + 1))
        st.set_yticklabels(["no data"] + labels[::-1], fontsize=8)
        st.set_ylim(-0.6, len(labels) + 0.6)
        last_row = row == nr - 1 or k == n - 1
        st.tick_params(axis="x", labelsize=8, labelbottom=last_row)
        if last_row:
            st.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
            st.set_xlabel("time (UTC)", fontsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
            st.spines[sp].set_visible(False)
    first.set_xlim(t0.replace(tzinfo=None), t1.replace(tzinfo=None))
    handles = [Line2D([], [], color=ink, lw=1, label=TXT["measure_label"]),
               Line2D([], [], color=line_color, lw=1.2, ls=(0, (4, 2)), label=TXT["line_label"]),
               Patch(color=ev_color, alpha=0.3, label="stress event"),
               Patch(color=gap_color, label=TXT["gap_label"])] + \
              [Patch(color=c, label=f"{k} warning") for k, c in colors.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.25 / fig.get_figheight()))
    fig.suptitle(f"Warnings around the {t0:%d %b %Y} crash ({TXT['scope']})",
                 fontsize=10.5, y=1 - 0.02 / fig.get_figheight() * 10)
    fig.subplots_adjust(top=1 - 1.05 / fig.get_figheight(), bottom=0.65 / fig.get_figheight(),
                        left=0.08 if nc > 1 else 0.1, right=0.97)
    fig.savefig(path, dpi=150)
    print(f"[ok] figure: {path}")


if __name__ == "__main__":
    main()
