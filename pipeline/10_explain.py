"""Explain the findings (descriptive; no model is fitted here).

A. Which side thins first in a stress event, and what trades and prices did before it.
   For each clean event (unlocked venues only): the side whose depth within 2 bps, relative to its
   own day's median, is lower at the start is the "lead" side (bid = buyers' side thinned). Then the
   30 minutes before and after, averaged by lead side: trade flow (OFI), price path, volatility,
   trade intensity and both sides' depth. Question: are bid-led events preceded by visible selling,
   which trade inputs can see and a depth-only rule cannot?

B. Clock clusters (17:44 and 08:30 New York): New York time or UTC? Daylight saving moves the NY clock
   against UTC by one hour, so the anchor shows which clock the cause keeps (see maic/explain.py).

Outputs  docs/results/explain/README.md, *.csv, fig_event_study.png, fig_clock.png

Example:
    python pipeline/10_explain.py --config configs/v2_base.yaml
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.calendar import scheduled_events  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.experiment import _locked  # noqa: E402
from maic.explain import (anchor_test, boot_ci, boot_diff, day_relative, event_windows, lead_side,  # noqa: E402
                          ny_clock, regular_grid)

FEAT = ["time", "mid_last", "OFI_60s", "OFI_300s", "RV_60s", "intensity_60s", "book_depth_2bps_min",
        "book_spread_bps_mean"]
SIDE = ["time", "bid_depth_2bps_min", "ask_depth_2bps_min"]
BEFORE, AFTER, PRE = 30, 30, (-15, -1)
PATH_VARS = {"OFI_60s": "trade flow (OFI, 1 min; <0 = selling)", "cumret_bps": "price change since -30 min (bps)",
             "RV_60s_rel": "volatility vs day median", "intensity_60s_rel": "trades per second vs day median",
             "bid_rel": "bid depth vs day median", "ask_rel": "ask depth vs day median"}
INK, GRID, MUTED = "#222222", "#E6E6E6", "#6E6E6E"
BID, BLUE = "#D55E00", "#0072B2"                    # Okabe-Ito vermillion (focus) and blue


def load_series(cfg, asset):
    f = pl.concat([io.read_parquet(p, columns=FEAT, only_existing=True)
                   for p in io.list_parquet(io.join(cfg.data_root, cfg.features_dir, asset))], how="diagonal_relaxed")
    s = pl.concat([io.read_parquet(p, columns=SIDE, only_existing=True)
                   for p in io.list_parquet(io.join(cfg.data_root, "side_bars", asset))], how="diagonal_relaxed")
    g = f.unique("time", keep="last").join(s.unique("time", keep="last"), on="time", how="left") \
        .with_columns(pl.lit(asset).alias("asset"))
    g = day_relative(g, ["bid_depth_2bps_min", "ask_depth_2bps_min", "RV_60s", "intensity_60s"])
    g = g.rename({"bid_depth_2bps_min_rel": "bid_rel", "ask_depth_2bps_min_rel": "ask_rel"})
    known = io.read_asset_table(cfg.data_root, cfg.labels_dir, asset).filter(pl.col("known")).select("time")
    ev = io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{asset}.parquet")).filter(~pl.col("start_censored"))
    return regular_grid(g.drop("asset")), known, ev


def plot_event_study(path_df: pl.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#BBBBBB", "font.size": 9})
    panels = ["OFI_60s", "cumret_bps", "RV_60s_rel", "bid_rel", "ask_rel", "intensity_60s_rel"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for ax, v in zip(axes.ravel(), panels):
        for lead, col, lab in (("ask", MUTED, "ask side thinned first"), ("bid", BID, "bid side thinned first")):
            d = path_df.filter((pl.col("lead") == lead) & (pl.col("var") == v)).sort("k")
            if d.height == 0:
                continue
            ax.fill_between(d["k"], d["lo"], d["hi"], color=col, alpha=0.15, lw=0)
            ax.plot(d["k"], d["mean"], color=col, lw=2 if lead == "bid" else 1.6, label=lab)
        ref = 0.0 if v in ("OFI_60s", "cumret_bps") else 1.0
        ax.axhline(ref, color="#BBBBBB", lw=0.8)
        ax.axvline(0, color="#BBBBBB", lw=0.8, ls=":")
        ax.set_title(PATH_VARS[v], fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("minutes from event start")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Before and after a stress event, by the side that thinned first (mean, 95% interval)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def plot_clock(rate: pl.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, clock, title, lo, hi, mark in (
            (axes[0], "ny_min", "New York clock", 16 * 60 + 30, 19 * 60, 17 * 60 + 44),
            (axes[1], "utc_min", "UTC clock", 20 * 60 + 30, 23 * 60 + 30, None)):
        for reg, col in (("EST (winter)", MUTED), ("EDT (summer)", BLUE)):
            d = rate.filter((pl.col("clock") == clock) & (pl.col("regime") == reg)
                            & pl.col("bin").is_between(lo, hi)).sort("bin")
            ax.plot(d["bin"], d["per_1000_min"], color=col, lw=1.8, label=reg)
        if mark:
            ax.axvline(mark, color=BID, lw=1, ls=":")
            ax.text(mark + 2, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 1, "17:44 NY", color=BID, fontsize=8)
        ticks = list(range(lo - lo % 30 + 30, hi + 1, 30))
        ax.set_xticks(ticks, [f"{t // 60:02d}:{t % 60:02d}" for t in ticks])
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("event starts per 1,000 known minutes")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Where the evening cluster sits on each clock (2-minute bins, unlocked venues)", fontsize=10,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def table(d: pl.DataFrame) -> list[str]:
    return ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + \
        ["| " + " | ".join("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |"
         for r in d.iter_rows()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "explain"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assets = [a for a in cfg.assets if not _locked(cfg, a)]

    wins, evs, starts_c, known_c = [], [], [], []
    for a in assets:
        g, known, ev = load_series(cfg, a)
        cols = ["mid_last", "OFI_60s", "OFI_300s", "RV_60s_rel", "intensity_60s_rel", "bid_rel", "ask_rel"]
        w = event_windows(g, ev["start"], cols, BEFORE, AFTER, cfg.features.bar_seconds)
        m0 = w.filter(pl.col("k") == -BEFORE).select("event", pl.col("mid_last").alias("_m0"))
        w = w.join(m0, on="event").with_columns(
            (np.log(pl.col("mid_last") / pl.col("_m0")) * 1e4).alias("cumret_bps")).drop("_m0", "mid_last")
        ls = lead_side(w)
        e = ev.select("start", "duration_s").with_row_index("event").with_columns(
            pl.col("event").cast(pl.Int64)).join(ls.with_columns(pl.col("event").cast(pl.Int64)), on="event",
                                                 how="left").sort("event")
        e = e.with_columns(pl.lit(a).alias("asset"))
        uid = len(evs) * 1_000_000
        evs.append(e.with_columns((pl.col("event") + uid).alias("event")))
        wins.append(w.with_columns((pl.col("event") + uid).alias("event")))
        starts_c.append(ny_clock(ev["start"]).with_columns(pl.lit(a).alias("asset"),
                                                         pl.Series("lead", e["lead"])))
        known_c.append(ny_clock(known["time"]).with_columns(pl.lit(a).alias("asset")))
        print(f"[ok] {a}: {ev.height} clean events, lead bid {int((e['lead'] == 'bid').sum())} / "
              f"ask {int((e['lead'] == 'ask').sum())}", flush=True)

    E = pl.concat(evs)
    E = E.with_columns(pl.Series("scheduled", scheduled_events(E)),
                       pl.col("asset").str.split(".").list.get(0).alias("venue"))
    W = pl.concat(wins).join(E.select("event", "lead"), on="event")
    S, K = pl.concat(starts_c), pl.concat(known_c)
    E = E.with_columns(S.select("ny_min", "regime", "weekend").to_series(0).alias("ny_min"),
                       S["regime"].alias("regime"), S["weekend"].alias("weekend"))

    # --- A. lead side shares
    def shares(d, by):
        return d.filter(pl.col("lead").is_not_null()).group_by(by).agg(
            pl.len().alias("events"), (pl.col("lead") == "bid").mean().round(3).alias("share_bid_led")).sort(by)
    E = E.with_columns(pl.when(pl.col("ny_min").is_between(17 * 60 + 40, 17 * 60 + 49)).then(pl.lit("17:40-17:49 NY"))
                       .when(pl.col("ny_min").is_between(8 * 60 + 25, 8 * 60 + 44) & ~pl.col("weekend"))
                       .then(pl.lit("08:25-08:44 NY weekdays")).otherwise(pl.lit("other times")).alias("clock_group"))
    lead_tabs = {"venue": shares(E, "venue"), "scheduled": shares(E, "scheduled"), "clock": shares(E, "clock_group")}
    all_share = shares(E.with_columns(pl.lit("all").alias("_a")), "_a")

    # --- A. event study paths and pre-event comparison
    rows = []
    for v in PATH_VARS:
        for (lead, k), d in W.filter(pl.col("lead").is_not_null()).group_by(["lead", "k"]):
            m, lo, hi = boot_ci(d[v].to_numpy(), 300, 0)
            rows.append({"lead": lead, "k": k, "var": v, "mean": m, "lo": lo, "hi": hi, "n": d.height})
    path_df = pl.DataFrame(rows).sort("var", "lead", "k")
    path_df.write_csv(out / "event_study.csv")
    pre = W.filter(pl.col("k").is_between(*PRE) & pl.col("lead").is_not_null()).group_by("event", "lead").agg(
        [pl.col(v).mean() for v in PATH_VARS if v != "cumret_bps"])
    last = W.filter(pl.col("k") == -1).select("event", "cumret_bps")
    pre = pre.join(last, on="event", how="left")
    comp = []
    for v in PATH_VARS:
        b = pre.filter(pl.col("lead") == "bid")[v].to_numpy()
        a = pre.filter(pl.col("lead") == "ask")[v].to_numpy()
        mb, mb_lo, mb_hi = boot_ci(b)
        ma, ma_lo, ma_hi = boot_ci(a)
        d, dlo, dhi = boot_diff(b, a)
        comp.append({"measure (15 min before start; price: at -1 min)": PATH_VARS[v], "bid-led": mb,
                     "bid 95%": f"[{mb_lo:.3f}, {mb_hi:.3f}]", "ask-led": ma, "ask 95%": f"[{ma_lo:.3f}, {ma_hi:.3f}]",
                     "difference": d, "diff 95%": f"[{dlo:.3f}, {dhi:.3f}]"})
    comp_df = pl.DataFrame(comp)
    comp_df.write_csv(out / "pre_event_by_side.csv")
    E.write_csv(out / "events.csv")

    # --- B. clock anchoring
    a1744 = anchor_test(S, K, 17 * 60 + 44)
    a0830 = anchor_test(S.filter(~pl.col("weekend")), K.filter(~pl.col("weekend")), 8 * 60 + 35, width=20)
    wk = []
    for name, f in (("weekdays", ~pl.col("weekend")), ("weekends", pl.col("weekend"))):
        wk.append(anchor_test(S.filter(f), K.filter(f), 17 * 60 + 44).filter(pl.col("reading") == "same NY time")
                  .with_columns(pl.lit(name).alias("days")))
    per_venue = []
    for v in sorted({x.split(".")[0] for x in assets}):
        f = pl.col("asset").str.starts_with(v)
        per_venue.append(anchor_test(S.filter(f), K.filter(f), 17 * 60 + 44).with_columns(pl.lit(v).alias("venue")))
    pl.concat([a1744.with_columns(pl.lit("17:44").alias("cluster")), a0830.with_columns(pl.lit("08:30").alias("cluster"))]
              ).write_csv(out / "anchor_test.csv")
    rate_rows = []
    for clock in ("ny_min", "utc_min"):
        s = S.with_columns((pl.col(clock) // 2 * 2).alias("bin")).group_by("regime", "bin").len("starts")
        k = K.with_columns((pl.col(clock) // 2 * 2).alias("bin")).group_by("regime", "bin").len("known")
        rate_rows.append(k.join(s, on=["regime", "bin"], how="left").with_columns(
            pl.col("starts").fill_null(0), pl.lit(clock).alias("clock")).with_columns(
            (pl.col("starts") / pl.col("known") * 1000).alias("per_1000_min")))
    rate = pl.concat(rate_rows)
    rate.write_csv(out / "clock_rate.csv")
    for fn, args_ in ((plot_event_study, (path_df, out / "fig_event_study.png")), (plot_clock, (rate, out / "fig_clock.png"))):
        try:
            fn(*args_)
        except ImportError:
            print("matplotlib missing: pip install matplotlib, then rerun for figures")

    sel = ["regime", "reading", "starts", "known_minutes", "per_1000_min", "x_all_day"]
    lines = ["# Explaining the findings (auto-generated by pipeline/10_explain.py)", "",
             f"Unlocked venues only ({', '.join(assets)}); clean events of the main target. Descriptive only.", "",
             "## A. Which side thins first", "",
             "Lead side = the side whose 2-bps depth, relative to its own day's median, is lower at the start.", ""]
    lines += table(all_share.drop("_a")) + [""] + table(lead_tabs["venue"]) + [""] + \
        table(lead_tabs["scheduled"]) + [""] + table(lead_tabs["clock"]) + [""]
    lines += ["## A. The 15 minutes before an event, by lead side", "",
              "Mean over events, 95% bootstrap intervals over events. Difference = bid-led minus ask-led.", ""]
    lines += table(comp_df) + ["", "![event study](fig_event_study.png)", ""]
    lines += ["## B. Is the 17:44 New York cluster tied to New York time or to UTC?", "",
              "Event starts per 1,000 known minutes in a 10-minute window, winter vs summer. If the cause keeps",
              "New York time, 'same NY time' is high in BOTH regimes. If it keeps UTC (fixed in winter), the",
              "summer cluster moves to 'NY +1h'; if fixed in summer, the winter one is at 'NY -1h'.",
              "x_all_day = rate / that regime's all-day rate.", ""]
    lines += table(a1744.select(sel)) + [""]
    lines += ["Weekdays vs weekends (same NY time):", ""] + table(pl.concat(wk).select(["days"] + sel)) + [""]
    lines += ["By venue:", ""] + table(pl.concat(per_venue).select(["venue"] + sel)) + [""]
    lines += ["## B. Control: the 08:30 New York weekday cluster (US data releases keep NY time)", ""] + \
        table(a0830.select(sel)) + ["", "![clock](fig_clock.png)", ""]
    (out / "README.md").write_text("\n".join(lines))
    print((out / "README.md").read_text())


if __name__ == "__main__":
    main()
