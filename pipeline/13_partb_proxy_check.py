"""Part B: choose the trade-based stand-in on the overlap with the real order-book target.

For Binance BTC/ETH/SOL, July-December 2025 (the months with both the real book target and the
trade archive), each stand-in is turned into stress events with the SAME rules as the main target
(past-only 7-day line, here the 99th percentile because higher = thinner; >= 2 minutes; 60-minute
cooldown) and its event starts are compared with the real depth events' starts.

Decision rule (fixed in docs/results/PARTB_DESIGN.md before running): the stand-in with the higher
pooled F1 at +-5 minutes is frozen. Also reported: +-2 and +-10 minutes, per symbol, and the
minute-level rank correlation of each stand-in with the real 2-bps depth.

    python pipeline/13_partb_proxy_check.py --config configs/v2_base.yaml
Outputs docs/results/partb/proxy_check.md, proxy_check.csv, choice.json
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.labels.events import stress_labels  # noqa: E402
from maic.partb import PROXIES, SURGE_PROXIES, add_surge_candidates, match_events  # noqa: E402

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
WINDOW = ("2025-07-01", "2026-01-01")
TOLS = (2, 5, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "partb"))
    ap.add_argument("--round", type=int, default=1, help="1: price-impact stand-ins; 2: trading-surge stand-ins")
    a = ap.parse_args()
    cands = PROXIES if a.round == 1 else SURGE_PROXIES
    tag = "" if a.round == 1 else "_r2"
    min_f1 = None if a.round == 1 else 0.25
    cfg = load_config(a.config)
    root, bs = cfg.data_root, cfg.features.bar_seconds
    lo, hi = (pl.lit(x).str.to_datetime(time_zone="UTC") for x in WINDOW)
    rows, corr = [], []
    for sym in SYMBOLS:
        asset = f"binance.{sym}"
        pb = pl.concat([io.read_parquet(f) for f in io.list_parquet(io.join(root, "binance_history/features", asset))
                        if "2025-" in f.rsplit("/", 1)[1]]).sort("time")
        if a.round == 2:
            pb = add_surge_candidates(pb)
        real_lab = io.read_asset_table(root, cfg.labels_dir, asset).select("time", "known")
        real_ev = io.read_parquet(io.join(root, cfg.events_dir, f"{asset}.parquet")).filter(~pl.col("start_censored"))
        depth = io.read_asset_table(root, cfg.features_dir, asset).select("time", "book_depth_2bps_min")
        real_known = set(real_lab.filter(pl.col("known"))["time"].dt.cast_time_unit("us").to_list())
        rs = real_ev.filter(pl.col("start").is_between(lo, hi, closed="left"))["start"].dt.cast_time_unit("us")
        for proxy in cands:
            ecfg = replace(cfg.events, measure=proxy, direction="above", quantile=1 - cfg.events.quantile)
            lab, ev = stress_labels(pb.select("time", proxy), ecfg, bs, asset=asset)
            ev = ev.filter(~pl.col("start_censored") & pl.col("start").is_between(lo, hi, closed="left"))
            pknown = set(lab.filter(pl.col("known"))["time"].dt.cast_time_unit("us").to_list())
            both = real_known & pknown                    # compare only where both sides can be judged
            r = np.array([t for t in rs.to_list() if t in both], dtype="datetime64[us]")
            p = np.array([t for t in ev["start"].dt.cast_time_unit("us").to_list() if t in both],
                         dtype="datetime64[us]")
            for tol in TOLS:
                m = match_events(r, p, tol)
                rows.append({"symbol": sym, "proxy": proxy, "tol_min": tol, **m,
                             "real_found": int(round(m["recall"] * m["real_events"])) if m["real_events"] else 0,
                             "proxy_right": int(round(m["precision"] * m["proxy_events"])) if m["proxy_events"] else 0})
            j = pb.select(pl.col("time").dt.cast_time_unit("us"), proxy).join(
                depth.with_columns(pl.col("time").dt.cast_time_unit("us")), on="time").filter(
                pl.col("time").is_between(lo, hi, closed="left")).drop_nulls().filter(pl.col(proxy).is_finite())
            rho = j.select(pl.corr(proxy, "book_depth_2bps_min", method="spearman")).item()
            corr.append({"symbol": sym, "proxy": proxy, "minutes": j.height, "spearman_vs_depth": round(rho, 3)})
        print(f"[ok] {sym}", flush=True)
    d = pl.DataFrame(rows)
    pooled = d.group_by("proxy", "tol_min").agg(pl.col("real_events").sum(), pl.col("proxy_events").sum(),
                                                pl.col("real_found").sum(), pl.col("proxy_right").sum()).with_columns(
        (pl.col("real_found") / pl.col("real_events")).alias("recall"),
        (pl.col("proxy_right") / pl.col("proxy_events")).alias("precision")).with_columns(
        pl.when((pl.col("recall") + pl.col("precision")) > 0)
        .then(2 * pl.col("recall") * pl.col("precision") / (pl.col("recall") + pl.col("precision")))
        .otherwise(0.0).alias("f1")                       # no matches at all = F1 0, never NaN
    ).sort("tol_min", "proxy")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d.write_csv(out / f"proxy_check{tag}.csv")
    at5 = pooled.filter(pl.col("tol_min") == 5).with_columns(pl.col("f1").fill_nan(0.0)).sort("f1", descending=True)
    best = at5["proxy"][0]
    passes = min_f1 is None or float(at5["f1"][0]) >= min_f1
    choice = {"proxy": best if passes else None, "best_candidate": best, "best_f1": float(at5["f1"][0]),
              "rule": "higher pooled F1 at +-5 min, Binance BTC/ETH/SOL, Jul-Dec 2025"
              + ("" if min_f1 is None else f"; round 2 (exploratory) also needs F1 >= {min_f1}"),
              "pooled_at_5min": at5.to_dicts()}
    (out / f"choice{tag}.json").write_text(json.dumps(choice, indent=2, default=str))

    def table(df):
        return ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)] + \
            ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.iter_rows()]
    lines = ["# Part B: which trade-based stand-in matches the real depth events? (auto-generated)", "",
             "Binance BTC/ETH/SOL, Jul-Dec 2025, minutes where both the real target and the stand-in can be judged.",
             "Same event rules as the main target (99th percentile, since higher = thinner). Event start times matched",
             "within +-tol minutes. Decision rule fixed beforehand: higher pooled F1 at +-5 minutes.", "",
             (f"Round 2 (EXPLORATORY: candidates chosen after round 1); minimum F1 {min_f1}." if min_f1 else ""), "",
             f"## Choice: **{choice['proxy'] or 'NONE reaches the minimum, Part B stops'}**", "",
             "## Pooled over the three coins", ""] + table(pooled) + \
        ["", "## Per coin (+-5 minutes)", ""] + table(d.filter(pl.col("tol_min") == 5).drop("tol_min")) + \
        ["", "## Minute-level rank correlation with the real 2-bps depth (negative = moves with thinning)", ""] + \
        table(pl.DataFrame(corr))
    (out / f"proxy_check{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
