"""Part B diagnostic: is the poor stand-in match real, or a timing bug?

Binance BTC/ETH/SOL, Jul-Dec 2025.
1. Offset scan: event-start matches (+-2 min) between real depth events and each stand-in's events,
   with the stand-in shifted by -60..+60 minutes. A peak away from 0 = clocks misaligned (a bug).
2. Event study: each stand-in (relative to its day median) around real depth event starts, and real
   2-bps depth (relative to its day median) around each stand-in's event starts, k = -30..+30 min.
3. Time check: first/last bar times and a sample of identical minutes from both sources.

    python pipeline/13b_partb_diagnose.py --config configs/v2_base.yaml
Output docs/results/partb/diagnose.md (+ csv)
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.explain import day_relative, event_windows, regular_grid  # noqa: E402
from maic.labels.events import stress_labels  # noqa: E402
from maic.partb import PROXIES, match_events  # noqa: E402

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
LO, HI = "2025-07-01", "2026-01-01"
SHIFTS = list(range(-60, 61, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "partb"))
    a = ap.parse_args()
    cfg = load_config(a.config)
    root, bs = cfg.data_root, cfg.features.bar_seconds
    lo, hi = (pl.lit(x).str.to_datetime(time_zone="UTC") for x in (LO, HI))
    scan, study, checks = [], [], []
    for sym in SYMBOLS:
        asset = f"binance.{sym}"
        pb = pl.concat([io.read_parquet(f) for f in io.list_parquet(io.join(root, "binance_history/features", asset))
                        if "2025-" in f.rsplit("/", 1)[1]]).sort("time").with_columns(pl.col("time").dt.cast_time_unit("us"))
        main_f = io.read_asset_table(root, cfg.features_dir, asset).select(
            pl.col("time").dt.cast_time_unit("us"), "book_depth_2bps_min", "close").sort("time")
        real_ev = io.read_parquet(io.join(root, cfg.events_dir, f"{asset}.parquet")).filter(
            ~pl.col("start_censored") & pl.col("start").is_between(lo, hi, closed="left"))
        rs = real_ev["start"].dt.cast_time_unit("us").to_numpy()
        # 3. time check: same minute, both sources' close price
        j = pb.select("time", pl.col("close").alias("close_archive")).join(
            main_f.select("time", pl.col("close").alias("close_provider")), on="time").filter(
            pl.col("time").is_between(lo, hi, closed="left")).drop_nulls()
        lag = []
        for sh in (-2, -1, 0, 1, 2):
            x = pb.select(pl.col("time") + pl.duration(minutes=sh), pl.col("close").alias("a")).join(
                main_f.select("time", pl.col("close").alias("b")), on="time").drop_nulls()
            lag.append((sh, float((x["a"] - x["b"]).abs().median())))
        checks.append({"symbol": sym, "archive_first": str(pb["time"].min()), "provider_first": str(main_f["time"].min()),
                       "minutes_both": j.height,
                       "median_close_diff_bps": round(float(((j["close_archive"] / j["close_provider"]).log().abs() * 1e4).median()), 3),
                       "best_shift_min (close match)": min(lag, key=lambda t: t[1])[0]})
        grid = regular_grid(day_relative(pb.select("time", *PROXIES).with_columns(pl.lit(asset).alias("asset")),
                                         list(PROXIES)).drop("asset"))
        dgrid = regular_grid(day_relative(main_f.select("time", "book_depth_2bps_min").with_columns(
            pl.lit(asset).alias("asset")), ["book_depth_2bps_min"]).drop("asset"))
        for proxy in PROXIES:
            ecfg = replace(cfg.events, measure=proxy, direction="above", quantile=1 - cfg.events.quantile)
            _, ev = stress_labels(pb.select("time", proxy), ecfg, bs, asset=asset)
            ev = ev.filter(~pl.col("start_censored") & pl.col("start").is_between(lo, hi, closed="left"))
            ps = ev["start"].dt.cast_time_unit("us").to_numpy()
            for sh in SHIFTS:
                m = match_events(rs, ps + np.timedelta64(sh, "m"), 2)
                scan.append({"symbol": sym, "proxy": proxy, "shift_min": sh,
                             "matches": int(round(m["recall"] * m["real_events"]))})
            w = event_windows(grid, real_ev["start"], [f"{proxy}_rel"], 30, 30, bs)
            s = w.group_by("k").agg(pl.col(f"{proxy}_rel").median().alias("median")).sort("k")
            study += [{"symbol": sym, "around": "real depth events", "series": proxy, "k": k, "median": v}
                      for k, v in s.iter_rows()]
            w2 = event_windows(dgrid, ev["start"], ["book_depth_2bps_min_rel"], 30, 30, bs)
            s2 = w2.group_by("k").agg(pl.col("book_depth_2bps_min_rel").median().alias("median")).sort("k")
            study += [{"symbol": sym, "around": f"{proxy} events", "series": "real 2-bps depth", "k": k, "median": v}
                      for k, v in s2.iter_rows()]
        print(f"[ok] {sym}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S, E, C = pl.DataFrame(scan), pl.DataFrame(study), pl.DataFrame(checks)
    S.write_csv(out / "diagnose_offset_scan.csv")
    E.write_csv(out / "diagnose_event_study.csv")
    pooled = S.group_by("proxy", "shift_min").agg(pl.col("matches").sum()).sort("proxy", "shift_min")
    peaks = pooled.sort("matches", descending=True).group_by("proxy", maintain_order=True).head(5)
    keyk = E.filter(pl.col("k").is_in([-30, -10, -5, -2, -1, 0, 1, 2, 5, 10, 30])).group_by(
        "around", "series", "k").agg(pl.col("median").mean().round(3)).sort("around", "series", "k")
    wide = keyk.pivot(on="k", index=["around", "series"], values="median")

    def table(df):
        return ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + \
            ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.iter_rows()]
    lines = ["# Part B diagnostic: is the poor stand-in match real or a timing bug? (auto-generated)", "",
             "## Time check: archive bars vs provider bars, same minutes", ""] + table(C) + \
        ["", "best_shift_min = shift of the archive clock that best matches the provider's close prices (0 = aligned).",
         "", "## Offset scan: matches (+-2 min) with the stand-in shifted; top 5 shifts per stand-in", ""] + table(peaks) + \
        ["", "Matches at shift 0 vs the best shift tell whether timing is off.", "",
         "## Event study (median over events, mean over coins; values relative to the day's median)", ""] + table(wide)
    (out / "diagnose.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
