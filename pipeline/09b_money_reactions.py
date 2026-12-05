"""Money simulation, round 2 (EXPLORATORY, decided 5 Dec 2026 after round 1 lost money for every policy).

Round 1 (frozen design) reacted to a warning by trading everything left at once; even perfect
foresight lost, because one big block costs more than the thinning it avoids. Round 2 asks:
is there any sensible reaction that pays, once trading fast is not free?

Protocol (fixed before running, see docs/results/ITERATIONS.md):
  stage oracle  TWAP vs PERFECT FORESIGHT only, four reactions (dump, speed, bump2, pause),
                book refill time 0 / 1 / 5 min. Also measures the prize: how much more a plain
                TWAP order pays when it meets a stress event. The reaction is chosen by ONE rule:
                largest perfect-foresight saving, unscheduled orders that met an event, 50% size,
                refill 1 min, and only if its 95% interval is above zero. The oracle carries no
                model information, so this choice cannot tune the models.
  stage models  the frozen models, baselines, placebo and oracle, ONCE, with the chosen reaction.

Outputs  docs/results/money_sim_r2/{oracle,models}_summary.csv, prize.csv, choice.json, README.md

Example:
    python pipeline/09b_money_reactions.py --config configs/v2_base.yaml --stage oracle
    python pipeline/09b_money_reactions.py --config configs/v2_base.yaml --stage models
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.calendar import DEFAULT_WINDOWS, horizon_touches_windows  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.experiment import _locked  # noqa: E402
from maic.money_sim import (REACTIONS, boot_matrix, boot_mean, make_orders, minute_book,  # noqa: E402
                            offset_table, resilient_cost, schedule, warn_at_offsets)
from maic.splits import make_folds  # noqa: E402

_spec = importlib.util.spec_from_file_location("ms1", ROOT / "pipeline" / "09_money_sim.py")
ms1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms1)

TAUS = (0.0, 1.0, 5.0)          # book refill time constant, minutes; 1 = main
MAIN_TAU, MAIN_SIZE = 1.0, 50


def load_everything(cfg, rroot: Path, baselines: str, oracle_only: bool):
    df, cuts, scorers = None, {}, {}
    if not oracle_only:
        for run, name in ms1.MODELS.items():
            if (rroot / run / "metrics.json").exists():
                d, c = ms1.load_scores(rroot / run, "model", name)
                df = d if df is None else df.join(d, on=ms1.KEYS, how="full", coalesce=True)
                cuts[name], scorers[name] = c, name
    base = pl.concat([pl.read_parquet(p) for p in sorted((rroot / baselines).glob("fold_*/scores.parquet"))],
                     how="diagonal_relaxed")
    bres = json.loads((rroot / baselines / "metrics.json").read_text())
    for col, name in ms1.BASELINES.items():
        d = base.select(*ms1.KEYS, pl.col(col).cast(pl.Float64).fill_nan(None).alias(name))
        df = d if df is None else df.join(d, on=ms1.KEYS, how="full", coalesce=True)
        if not oracle_only:
            cuts[name] = {f["fold"]: f["scores"][col]["cut"] for f in bres["folds"] if col in f.get("scores", {})}
            scorers[name] = name
    df = df.with_columns(pl.col("time").dt.cast_time_unit("us")).sort("asset", "time")
    assets = sorted(a for a in df["asset"].unique().to_list() if not _locked(cfg, a))
    df = df.filter(pl.col("asset").is_in(assets))
    events = pl.concat([io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{a}.parquet")) for a in assets],
                       how="diagonal_relaxed")
    if "start_censored" in events.columns:
        events = events.filter(~pl.col("start_censored"))
    events = events.with_columns(pl.col("start").dt.cast_time_unit("us"))
    return df, cuts, scorers, assets, events


def run_asset(cfg, a, pol, reactions, sizes, windows, every, threads, H):
    """Rows: one per order x size x tau x policy(+reaction), on the common set of orders."""
    orders = make_orders(a, windows, every, cfg.model.seed)               # same orders as round 1
    photos = ms1.photos_at(cfg, a, offset_table(orders)["t"], threads)
    book = minute_book(orders, photos)
    unsched = ~horizon_touches_windows(orders["arrival"].dt.truncate("1m"), H,
                                       cfg.scheduled_windows or DEFAULT_WINDOWS)
    ev = np.sort(pl.Series(pol["_events"].get(a, [])).cast(pl.Int64).to_numpy())
    t_us = orders["arrival"].dt.epoch("us").to_numpy()
    met = np.searchsorted(ev, t_us + H * 60_000_000, "right") > np.searchsorted(ev, t_us, "left")
    plans = {"TWAP": schedule("dump", np.zeros((orders.height, 61), bool))}
    for name, w in pol.items():
        if name.startswith("_"):
            continue
        W = warn_at_offsets(orders, w)
        for r in reactions:
            plans[f"{name} · {r}" if len(reactions) > 1 else name] = schedule(r, W)
    base = orders.select("asset", "order_id", "fold", "arrival", "side").with_columns(
        pl.Series("unscheduled", unsched), pl.Series("met_event", met))
    rows, fit_rows = [], []
    reacted = {k: ~np.isclose(v, plans["TWAP"]).all(axis=1) for k, v in plans.items()}
    for pct in sizes:
        size = pol["_sizes"][a] * pct / 100
        for tau in TAUS:
            res = {k: resilient_cost(v, size, book, tau) for k, v in plans.items()}
            keep = np.logical_and.reduce([r["fit"] for r in res.values()])
            fit_rows.append({"asset": a, "size_pct": pct, "tau_min": tau, "orders": orders.height,
                             "used": int(keep.sum())})
            for k, r in res.items():
                rows.append(base.with_columns(
                    pl.lit(k).alias("policy"), pl.lit(pct).alias("size_pct"), pl.lit(tau).alias("tau_min"),
                    pl.Series("impact_bps", r["impact_bps"]), pl.lit(np.nan).alias("shortfall_bps"),
                    pl.Series("dump_slice", np.where(reacted[k], 0, 6))).filter(pl.Series(keep)))
    return pl.concat(rows), fit_rows, orders.height


def prize(o: pl.DataFrame, n_boot: int, seed: int) -> pl.DataFrame:
    """How much more a plain TWAP order pays when it meets a stress event (bps)."""
    t = o.filter(pl.col("policy") == "TWAP")
    day = pl.Series(np.unique(t["arrival"].dt.date().to_numpy(), return_inverse=True)[1]).to_numpy()
    W = boot_matrix(int(day.max()) + 1, n_boot, seed)
    out = []
    for (sub, pct, tau), g in t.with_columns(pl.Series("day", day)).group_by(
            ["unscheduled", "size_pct", "tau_min"], maintain_order=True):
        for name, m in (("met an event", g["met_event"]), ("no event", ~g["met_event"])):
            x = g.filter(m)
            e = boot_mean(x["impact_bps"].to_numpy(), x["day"].to_numpy(), W)
            out.append({"unscheduled_only": sub, "size_pct": pct, "tau_min": tau, "orders": name,
                        "n": x.height, "twap_cost_bps": round(e[0], 4), "ci_low": round(e[1], 4),
                        "ci_high": round(e[2], 4)})
    return pl.DataFrame(out).sort("unscheduled_only", "size_pct", "tau_min", "orders")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["oracle", "models"], required=True)
    ap.add_argument("--reaction", choices=REACTIONS, help="models stage: override the oracle's choice (logged)")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--baselines", default="v2_baselines")
    ap.add_argument("--every-minutes", type=float, default=15)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "money_sim_r2"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    rroot, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    H = cfg.events.horizon_minutes
    oracle = args.stage == "oracle"

    if oracle:
        reactions = list(REACTIONS)
    else:
        choice = json.loads((out / "choice.json").read_text()) if (out / "choice.json").exists() else {}
        reaction = args.reaction or choice.get("reaction")
        if not reaction:
            sys.exit("[stop] no reaction chosen: the oracle stage found none that pays (see choice.json). "
                     "Pass --reaction only as a logged, deliberate override.")
        if args.reaction and args.reaction != choice.get("reaction"):
            print(f"[override] using --reaction {args.reaction} instead of the oracle's {choice.get('reaction')}")
        reactions = [reaction]

    df, cuts, scorers, assets, events = load_everything(cfg, rroot, args.baselines, oracle)
    if oracle:
        pol = {"Perfect foresight": ms1.foresight(df.select("asset", "time"), events, H)}
    else:
        pol = ms1.build_warnings(df, cuts, scorers, events, H, cfg.warning_min_minutes, cfg.model.seed)
    sizes = json.loads((rroot / "money_sim" / "sizes.json").read_text())
    pol["_sizes"] = {a: sizes[a]["median_one_side_2bps_usdt"] for a in assets}
    pol["_events"] = {a: events.filter(pl.col("asset") == a)["start"].dt.epoch("us").to_list() for a in assets}
    folds = make_folds(cfg.split.folds, H, cfg.split.embargo_minutes)
    windows = [(f.number, f.test_start, f.test_end) for f in folds]
    print(f"[load] stage {args.stage}, reactions {reactions}, {len(pol) - 2} warning policies, "
          f"{len(assets)} series ({time.time() - t0:.0f}s)", flush=True)

    parts, fits = [], []
    for a in assets:
        ta = time.time()
        rows, fr, n = run_asset(cfg, a, pol, reactions, ms1.SIZES, windows, args.every_minutes, args.threads, H)
        parts.append(rows)
        fits += fr
        print(f"[ok] {a}: {n:,} orders, {time.time() - ta:.0f}s", flush=True)
    o = pl.concat(parts)
    run_dir = rroot / "money_sim_r2"
    run_dir.mkdir(parents=True, exist_ok=True)
    o.write_parquet(run_dir / f"{args.stage}_orders.parquet")
    pl.DataFrame(fits).write_csv(out / f"{args.stage}_fit.csv")

    if oracle:
        pairs = []
    else:
        names = [m for m in ms1.MODELS.values() if m in scorers]
        pairs = [(m, "State rule") for m in names] + \
            [(f"{m} @{p:g}%", f"State rule @{p:g}%") for m in names for p in ms1.BUDGETS] + \
            [("XGBoost", "Random (placebo)")]
    summ = pl.concat([ms1.summarise(o.filter(pl.col("tau_min") == tau).drop("tau_min"), pairs, args.n_boot,
                                    cfg.model.seed).with_columns(pl.lit(tau).alias("tau_min")) for tau in TAUS])
    summ = summ.drop([c for c in summ.columns if c.startswith("shortfall")])
    summ.write_csv(out / f"{args.stage}_summary.csv")

    def table(d):
        return ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + \
            ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in d.iter_rows()]

    head = summ.filter((pl.col("group") == "all series") & (pl.col("side") == "all")
                       & (pl.col("size_pct") == MAIN_SIZE) & ~pl.col("policy").str.contains("@"))
    lines = [f"# Money simulation round 2, stage {args.stage} (EXPLORATORY; auto-generated by "
             "pipeline/09b_money_reactions.py)", "",
             "Saving vs TWAP in bps per order (positive = cheaper). Book refill time tau in minutes "
             "(0 = instant, as in round 1; 1 = main). 50% size. 95% intervals: 1-day block bootstrap.", ""]
    if oracle:
        pz = prize(o, args.n_boot, cfg.model.seed)
        pz.write_csv(out / "prize.csv")
        lines += ["## The prize: plain TWAP cost, orders that met an event vs not (50% size)", ""] + table(
            pz.filter(pl.col("size_pct") == MAIN_SIZE).drop("size_pct")) + [""]
        cand = head.filter((pl.col("subset") == "unscheduled") & (pl.col("orders") == "met an event")
                           & (pl.col("tau_min") == MAIN_TAU)).sort("save_bps", descending=True)
        best = cand.row(0, named=True) if cand.height else None
        pays = best is not None and best["ci_low"] > 0
        choice = {"reaction": best["policy"].split(" · ")[1] if pays else None,
                  "rule": "largest perfect-foresight saving; unscheduled orders that met an event; 50% size; "
                          "tau 1 min; 95% CI above zero",
                  "candidates": cand.select("policy", "save_bps", "ci_low", "ci_high").to_dicts()}
        (out / "choice.json").write_text(json.dumps(choice, indent=2))
        lines += [f"## Choice: **{choice['reaction'] or 'NONE pays, stop here'}**", ""]
    for sub in ("unscheduled", "all"):
        for o_ in ("met an event", "all"):
            lines += [f"## {sub} rows, {o_} orders", ""] + table(
                head.filter((pl.col("subset") == sub) & (pl.col("orders") == o_)).select(
                    "tau_min", "policy", "n_orders", "share_dumped", "save_bps", "ci_low", "ci_high",
                    "save_usdt_per_1m").sort("tau_min", "policy")) + [""]
    lines += ["## Orders used (book valid for 60 min and every fill fits)", ""] + table(pl.DataFrame(fits)) + [""]
    (out / f"README_{args.stage}.md").write_text("\n".join(lines))
    print(f"[done] stage {args.stage}: {o.height:,} rows -> {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
