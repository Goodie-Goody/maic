"""Money simulation: does acting on the frozen warnings cut trading costs?

Design (frozen): docs/results/MONEY_SIM_DESIGN.md. Code: src/maic/money_sim.py.

Inputs   results/{run}/metrics.json + fold_*/scores.parquet (frozen models + baselines),
         photos/{series}/{YYYY-MM}/{YYYY-MM-DD}.parquet (per-second book), events/{series}.parquet
Outputs  results/money_sim/orders.parquet      every order x size x policy (cost, shortfall, dump slice)
         results/money_sim/sizes.json          order sizes, fixed from months before the first test month
         docs/results/money_sim/summary.csv    saving vs TWAP with 95% day-block intervals, every cut
         docs/results/money_sim/fit.csv        orders that had no book / did not fit, per series and size
         docs/results/money_sim/README.md      headline tables

Example:
    python pipeline/09_money_sim.py --config configs/v2_base.yaml
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.calendar import DEFAULT_WINDOWS, horizon_touches_windows  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.experiment import _locked  # noqa: E402
from maic.money_sim import (BANDS, boot_matrix, boot_mean, budget_flags, circular_shift, foresight,  # noqa: E402
                            make_orders, persist, run_policy, slice_costs, slice_table, warn_at_slices)
from maic.splits import make_folds  # noqa: E402

MODELS = {"v2_xgboost_both_rel": "XGBoost", "v2_logreg_both_rel": "Logistic", "v2_lstm_both_rel": "LSTM"}
BASELINES = {"depth_vs_threshold": "State rule", "clock": "Clock"}
SIZES = (25, 50, 100)                 # % of median one-side depth within 2 bps
BUDGETS = (1.0, 2.0, 5.0)
PHOTO_COLS = ["time", "valid", "crossed", "mid", "spread_bps"] + [f"{s}_{k}" for s in ("bid", "ask") for k in BANDS]
KEYS = ["time", "asset", "fold"]


def load_scores(rdir: Path, column: str, rename: str) -> tuple[pl.DataFrame, dict]:
    res = json.loads((rdir / "metrics.json").read_text())
    df = pl.concat([pl.read_parquet(p) for p in sorted(rdir.glob("fold_*/scores.parquet"))], how="diagonal_relaxed")
    cuts = {f["fold"]: f["scores"][column]["cut"] for f in res["folds"] if column in f.get("scores", {})}
    return df.select(*KEYS, pl.col(column).cast(pl.Float64).fill_nan(None).alias(rename)), cuts


def photo_files(data_root: str, sid: str) -> dict[str, str]:
    """date (YYYY-MM-DD) -> photo file."""
    fs = [f for f in io.list_all(io.join(data_root, "photos", sid)) if f.endswith(".parquet")]
    return {f.rsplit("/", 1)[-1][:-8]: f for f in fs}


def order_sizes(cfg, assets, first_test, threads) -> dict:
    """Median one-side depth within 2 bps over valid seconds before the first test month."""
    out = {}
    for sid in assets:
        files = [f for d, f in sorted(photo_files(cfg.data_root, sid).items()) if d < first_test.strftime("%Y-%m-%d")]
        with ThreadPoolExecutor(threads) as ex:
            parts = list(ex.map(lambda p: io.read_parquet(p, columns=["valid", "crossed", "bid_2", "ask_2"]), files))
        d = pl.concat(parts).filter(pl.col("valid") & ~pl.col("crossed").fill_null(True))
        both = pl.concat([d["bid_2"], d["ask_2"]]).drop_nulls().drop_nans()
        out[sid] = {"median_one_side_2bps_usdt": float(both.median()), "days": len(files), "seconds": d.height}
        print(f"[size] {sid}: median one-side 2-bps depth {out[sid]['median_one_side_2bps_usdt']:,.0f} USDT "
              f"({len(files)} days)", flush=True)
    return out


def photos_at(cfg, sid, times: pl.Series, threads) -> pl.DataFrame:
    files = photo_files(cfg.data_root, sid)
    need = pl.DataFrame({"time": times.dt.truncate("1s").unique()})
    days = sorted(set(need["time"].dt.strftime("%Y-%m-%d").to_list()) & set(files))

    def one(day):
        p = io.read_parquet(files[day], columns=PHOTO_COLS)
        p = p.with_columns(pl.col("time").dt.truncate("1s").dt.cast_time_unit("us"))
        return p.join(need.with_columns(pl.col("time").dt.cast_time_unit("us")), on="time", how="semi")

    with ThreadPoolExecutor(threads) as ex:
        parts = [p for p in ex.map(one, days) if p.height]
    return pl.concat(parts, how="diagonal_relaxed").unique("time", keep="first") if parts else \
        pl.DataFrame(schema={c: pl.Float64 for c in PHOTO_COLS})


def build_warnings(df: pl.DataFrame, cuts: dict, scorers: dict, events, H, min_minutes, seed) -> dict:
    """policy name -> (asset, time, w) after the 2-minute hold rule."""
    pol = {}
    base = df.select("asset", "time", "fold")
    for col, name in scorers.items():
        c = df["fold"].replace_strict({f: cuts[col].get(f, float("inf")) for f in df["fold"].unique()},
                                      return_dtype=pl.Float64)
        w = (df[col] >= c).fill_null(False)
        pol[name] = persist(base.with_columns(w.alias("w")), min_minutes)
        for pct in BUDGETS:
            pol[f"{name} @{pct:g}%"] = persist(base.with_columns(budget_flags(df, col, pct)), min_minutes)
    if "XGBoost" in pol:
        x = pol["XGBoost"].join(base, on=["asset", "time"], how="left")
        pol["Random (placebo)"] = circular_shift(x, seed).select("asset", "time", "w")
    pol["Perfect foresight"] = foresight(base, events, H)
    return pol


def summarise(orders: pl.DataFrame, pairs: list[tuple[str, str]], n_boot: int, seed: int) -> pl.DataFrame:
    """Saving vs TWAP (bps per order; USDT per 1m traded = bps x 100), every cut, 95% day-block CI."""
    tw = orders.filter(pl.col("policy") == "TWAP").select(
        "asset", "order_id", "size_pct", pl.col("impact_bps").alias("tw_i"), pl.col("shortfall_bps").alias("tw_s"))
    o = orders.filter(pl.col("policy") != "TWAP").join(tw, on=["asset", "order_id", "size_pct"]).with_columns(
        (pl.col("tw_i") - pl.col("impact_bps")).alias("save_impact"),
        (pl.col("tw_s") - pl.col("shortfall_bps")).alias("save_shortfall"))
    # paired: model saving minus state-rule saving, same orders
    extra = []
    for a, b in pairs:
        if not {a, b} <= set(o["policy"].unique()):
            continue
        A = o.filter(pl.col("policy") == a)
        B = o.filter(pl.col("policy") == b).select("asset", "order_id", "size_pct",
                                                   pl.col("save_impact").alias("bi"), pl.col("save_shortfall").alias("bs"))
        extra.append(A.join(B, on=["asset", "order_id", "size_pct"]).with_columns(
            pl.lit(f"{a} minus {b}").alias("policy"), (pl.col("save_impact") - pl.col("bi")).alias("save_impact"),
            (pl.col("save_shortfall") - pl.col("bs")).alias("save_shortfall")).select(o.columns))
    o = pl.concat([o] + extra)
    days = o["arrival"].dt.date()
    day_ix = pl.Series(np.unique(days.to_numpy(), return_inverse=True)[1])
    o = o.with_columns(day_ix.alias("day"), pl.col("asset").str.split(".").list.get(0).alias("venue"))
    W = boot_matrix(int(o["day"].max()) + 1, n_boot, seed)
    cuts = {"subset": [("all", None), ("unscheduled", pl.col("unscheduled"))],
            "orders": [("all", None), ("met an event", pl.col("met_event"))],
            "side": [("all", None), ("buy", pl.col("side") == 1), ("sell", pl.col("side") == -1)]}
    groups = [("all series", None)] + [(v, pl.col("venue") == v) for v in sorted(o["venue"].unique())] \
        + [(a, pl.col("asset") == a) for a in sorted(o["asset"].unique())]
    rows = []
    for (gname, gf) in groups:
        g = o if gf is None else o.filter(gf)
        for sname, sf in cuts["subset"]:
            s = g if sf is None else g.filter(sf)
            for oname, of in cuts["orders"]:
                t = s if of is None else s.filter(of)
                for dname, df_ in cuts["side"]:
                    u = t if df_ is None else t.filter(df_)
                    for (pol, size), part in u.group_by(["policy", "size_pct"], maintain_order=True):
                        d = part["day"].to_numpy()
                        si = boot_mean(part["save_impact"].to_numpy(), d, W)
                        ss = boot_mean(part["save_shortfall"].to_numpy(), d, W)
                        rows.append({"group": gname, "subset": sname, "orders": oname, "side": dname,
                                     "policy": pol, "size_pct": size, "n_orders": part.height,
                                     "share_dumped": round(float((part["dump_slice"] < 6).mean()), 3),
                                     "save_bps": round(si[0], 4), "ci_low": round(si[1], 4), "ci_high": round(si[2], 4),
                                     "save_usdt_per_1m": round(si[0] * 100, 1),
                                     "shortfall_save_bps": round(ss[0], 4), "shortfall_ci_low": round(ss[1], 4),
                                     "shortfall_ci_high": round(ss[2], 4)})
    return pl.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--baselines", default="v2_baselines")
    ap.add_argument("--every-minutes", type=float, default=15)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "money_sim"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    rroot = Path(args.results)
    t0 = time.time()

    # 1. frozen scores and their own cuts (chosen on training data only)
    df, cuts, scorers = None, {}, {}
    for run, name in MODELS.items():
        if (rroot / run / "metrics.json").exists():
            d, c = load_scores(rroot / run, "model", name)
            df = d if df is None else df.join(d, on=KEYS, how="full", coalesce=True)
            cuts[name], scorers[name] = c, name
    base = pl.concat([pl.read_parquet(p) for p in sorted((rroot / args.baselines).glob("fold_*/scores.parquet"))],
                     how="diagonal_relaxed")
    bres = json.loads((rroot / args.baselines / "metrics.json").read_text())
    for col, name in BASELINES.items():
        df = df.join(base.select(*KEYS, pl.col(col).cast(pl.Float64).fill_nan(None).alias(name)), on=KEYS,
                     how="full", coalesce=True)
        cuts[name] = {f["fold"]: f["scores"][col]["cut"] for f in bres["folds"] if col in f.get("scores", {})}
        scorers[name] = name
    df = df.with_columns(pl.col("time").dt.cast_time_unit("us")).sort("asset", "time")
    assets = sorted(a for a in df["asset"].unique().to_list() if not _locked(cfg, a))
    df = df.filter(pl.col("asset").is_in(assets))
    print(f"[load] {df.height:,} scored minutes, {len(assets)} series, policies from {list(scorers)}", flush=True)

    events = pl.concat([io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{a}.parquet")) for a in assets],
                       how="diagonal_relaxed")
    if "start_censored" in events.columns:
        events = events.filter(~pl.col("start_censored"))
    events = events.with_columns(pl.col("start").dt.cast_time_unit("us"))
    H = cfg.events.horizon_minutes
    pol = build_warnings(df, cuts, scorers, events, H, cfg.warning_min_minutes, cfg.model.seed)
    print(f"[warn] {len(pol)} warning policies built ({time.time() - t0:.0f}s)", flush=True)

    # 2. order sizes from months before the first test month (fixed for the whole test)
    folds = make_folds(cfg.split.folds, H, cfg.split.embargo_minutes)
    run_dir = rroot / "money_sim"
    run_dir.mkdir(parents=True, exist_ok=True)
    sizes_path = run_dir / "sizes.json"
    sizes = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
    missing = [a for a in assets if a not in sizes]
    if missing:
        sizes |= order_sizes(cfg, missing, folds[0].test_start, args.threads)
        sizes_path.write_text(json.dumps(sizes, indent=2))

    # 3. orders, costs and every policy, one series at a time
    windows = [(f.number, f.test_start, f.test_end) for f in folds]
    all_rows, fit_rows = [], []
    for a in assets:
        ta = time.time()
        orders = make_orders(a, windows, args.every_minutes, cfg.model.seed)
        st = slice_table(orders)
        photos = photos_at(cfg, a, st["t"], args.threads)
        arr_min = orders["arrival"].dt.truncate("1m")
        unsched = ~horizon_touches_windows(arr_min, H, cfg.scheduled_windows or DEFAULT_WINDOWS)
        ev = np.sort(events.filter(pl.col("asset") == a)["start"].dt.epoch("us").to_numpy())
        t_us = orders["arrival"].dt.epoch("us").to_numpy()
        met = np.searchsorted(ev, t_us + H * 60_000_000, "right") > np.searchsorted(ev, t_us, "left")
        warns = {name: warn_at_slices(orders, w) for name, w in pol.items()}
        side = orders["side"].to_numpy()
        for pct in SIZES:
            size = sizes[a]["median_one_side_2bps_usdt"] * pct / 100
            c = slice_costs(orders, photos, size)
            fit_rows.append({"asset": a, "size_pct": pct, "size_usdt": round(size, 0), "orders": orders.height,
                             "no_book": int((~c["has_book"]).sum()),
                             "twap_did_not_fit": int((c["has_book"] & ~c["twap_fit"]).sum()),
                             "dump_did_not_fit": int((c["twap_fit"] & ~c["fit"]).sum()),
                             "used": int(c["fit"].sum())})
            keep = c["fit"]
            common = orders.select("asset", "order_id", "fold", "arrival", "side").with_columns(
                pl.Series("unscheduled", unsched), pl.Series("met_event", met), pl.lit(pct).alias("size_pct"))
            for name, w in [("TWAP", np.zeros((orders.height, 6), bool))] + list(warns.items()):
                r = run_policy(c, w, side)
                all_rows.append(common.with_columns(
                    pl.lit(name).alias("policy"), pl.Series("impact_bps", r["impact_bps"]),
                    pl.Series("shortfall_bps", r["shortfall_bps"]), pl.Series("dump_slice", r["dump_slice"]))
                    .filter(pl.Series(keep)))
        print(f"[ok] {a}: {orders.height:,} orders, {photos.height:,} photo seconds, "
              f"{time.time() - ta:.0f}s", flush=True)

    orders_all = pl.concat(all_rows)
    orders_all.write_parquet(run_dir / "orders.parquet")
    fit = pl.DataFrame(fit_rows)
    pairs = [(m, "State rule") for m in MODELS.values()] + \
        [(f"{m} @{p:g}%", f"State rule @{p:g}%") for m in MODELS.values() for p in BUDGETS] + \
        [("XGBoost", "Random (placebo)")]
    summ = summarise(orders_all, pairs, args.n_boot, cfg.model.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summ.write_csv(out / "summary.csv")
    fit.write_csv(out / "fit.csv")
    (out / "sizes.json").write_text(json.dumps(sizes, indent=2))

    def table(d):
        return ["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + \
            ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in d.iter_rows()]

    head = summ.filter((pl.col("group") == "all series") & (pl.col("side") == "all")
                       & (pl.col("size_pct") == 50) & ~pl.col("policy").str.contains("@"))
    lines = ["# Money simulation (auto-generated by pipeline/09_money_sim.py)", "",
             "Saving vs TWAP in bps per order (positive = cheaper than TWAP); USDT per 1m traded = bps x 100.",
             "95% intervals: 1-day block bootstrap. 'X minus Y' rows are paired: same orders, same days.",
             "Design: docs/results/MONEY_SIM_DESIGN.md. Size here: 50% of median one-side 2-bps depth.", ""]
    for sub in ("unscheduled", "all"):
        for o_ in ("all", "met an event"):
            lines += [f"## {sub} rows, {o_} orders", ""] + table(
                head.filter((pl.col("subset") == sub) & (pl.col("orders") == o_)).select(
                    "policy", "n_orders", "share_dumped", "save_bps", "ci_low", "ci_high", "save_usdt_per_1m")) + [""]
    sides = summ.filter((pl.col("group") == "all series") & (pl.col("size_pct") == 50) & (pl.col("subset") == "unscheduled")
                        & (pl.col("orders") == "met an event") & pl.col("policy").is_in(["XGBoost", "Logistic", "State rule"]))
    lines += ["## Buy vs sell (unscheduled, orders that met an event)", ""] + table(
        sides.select("policy", "side", "n_orders", "save_bps", "ci_low", "ci_high")) + [""]
    lines += ["## Orders that could not be priced", ""] + table(fit) + [""]
    (out / "README.md").write_text("\n".join(lines))
    print(f"[done] {orders_all.height:,} order-policy rows -> {out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
