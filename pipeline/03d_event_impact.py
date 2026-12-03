"""Does a stress event matter? (construct check for the target, Step 6a)

For each clean event, the 30 minutes after it starts are compared with the
same 30 minutes of New York clock time on nearby days (up to 7 days before
and after) when there was no event on that series within 60 minutes:

    abs_move_bps   |mid-price change| over the 30 minutes
    rv_bps         realised volatility of 1-minute returns over the 30 minutes
    spread_bps     average bid-ask spread
    depth_2bps     median depth within 2 bps (should be lower: sanity check)
    volume         traded quantity

ratio = event value / median of its matched calm values. Also reported: the
volatility at onset as a percentile of the previous 7 days on the same series
("was volatility already high?" -> is the target just volatility?).

Output: docs/labels/impact.csv (one row per event) and docs/labels/impact.md

Example:
    python pipeline/03d_event_impact.py --config configs/v2_base.yaml
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.calendar import NY, scheduled_events  # noqa: E402
from maic.config import load_config  # noqa: E402

COLS = ["time", "mid_last", "book_spread_bps_mean", "ret_bar", "volume", "book_depth_2bps_min", "RV_300s"]
H = 30
METRICS = ["abs_move_bps", "rv_bps", "spread_bps", "depth_2bps", "volume"]


def window_stats(g: dict, i: np.ndarray) -> dict:
    """Stats over bars i .. i+H-1 (i = first stressed bar); reference mid at i-1."""
    n = len(g["mid"])
    out = {k: np.full(len(i), np.nan) for k in METRICS}
    for r, a in enumerate(i):
        if a < 1 or a + H > n:
            continue
        sl = slice(a, a + H)
        m0, m1 = g["mid"][a - 1], g["mid"][a + H - 1]
        if np.isfinite(m0) and np.isfinite(m1) and m0 > 0:
            out["abs_move_bps"][r] = abs(np.log(m1 / m0)) * 1e4
        rets = g["ret"][sl]
        if np.isfinite(rets).sum() >= H * 0.8:
            out["rv_bps"][r] = np.sqrt(np.nansum(rets ** 2)) * 1e4
        for k, key in (("spread_bps", "spread"), ("depth_2bps", "depth"), ("volume", "volume")):
            v = g[key][sl]
            if np.isfinite(v).sum() >= H * 0.8:
                out[k][r] = np.nanmedian(v) if k == "depth_2bps" else (np.nansum(v) if k == "volume" else np.nanmean(v))
    return out


def series_impact(feats: pl.DataFrame, events: pl.DataFrame, all_events: pl.DataFrame,
                  bar_seconds: int = 60) -> pl.DataFrame:
    f = feats.sort("time").unique("time", keep="last", maintain_order=True)
    tu, tz = f.schema["time"].time_unit, f.schema["time"].time_zone
    grid = pl.DataFrame({"time": pl.datetime_range(f["time"].min(), f["time"].max(), f"{bar_seconds}s",
                                                    eager=True, time_unit=tu, time_zone=tz)})
    g = grid.join(f, on="time", how="left")
    arr = lambda c: g[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
    G = {"mid": arr("mid_last"), "ret": arr("ret_bar"), "spread": arr("book_spread_bps_mean"),
         "depth": arr("book_depth_2bps_min"), "volume": arr("volume")}
    rv = arr("RV_300s")
    t = g["time"]
    t0 = t[0]
    idx_of = lambda ts: ((ts - t0).dt.total_seconds() // bar_seconds).cast(pl.Int64).to_numpy()  # noqa: E731
    n, per_day = g.height, 86400 // bar_seconds
    tt = t if t.dtype.time_zone else t.dt.replace_time_zone("UTC")
    off = ((tt.dt.convert_time_zone(NY).dt.replace_time_zone(None) - tt.dt.replace_time_zone(None))
           .dt.total_seconds().to_numpy() // bar_seconds).astype(np.int64)

    ev_i = idx_of(events["start"])
    busy = np.zeros(n + 1, np.int64)                          # any event on this series within +-60 min
    for a in idx_of(all_events["start"]):
        lo, hi = max(a - 60, 0), min(a + 60, n)
        if lo < hi:
            busy[lo] += 1
            busy[hi] -= 1
    busy = np.cumsum(busy)[:n] > 0

    ev = window_stats(G, ev_i)
    ctrl = {k: np.full((len(ev_i), 14), np.nan) for k in METRICS}
    col = 0
    for k in list(range(-7, 0)) + list(range(1, 8)):
        j0 = ev_i + k * per_day
        ok0 = (j0 >= 0) & (j0 < n)
        j = np.where(ok0, j0 + off[np.clip(ev_i, 0, n - 1)] - off[np.clip(j0, 0, n - 1)], -1)
        ok = ok0 & (j >= 1) & (j + H <= n)
        ok[ok] &= ~busy[j[ok]]
        s = window_stats(G, np.where(ok, j, -1))
        for m in METRICS:
            ctrl[m][:, col] = s[m]
        col += 1

    pct = np.full(len(ev_i), np.nan)                          # RV at onset vs the previous 7 days
    for r, a in enumerate(ev_i):
        if a < 1:
            continue
        past = rv[max(0, a - 7 * per_day):a - 1]
        past = past[np.isfinite(past)]
        if len(past) > 1000 and np.isfinite(rv[a - 1]):
            pct[r] = (past < rv[a - 1]).mean()

    out = events.select("asset", "start", "duration_s").with_columns(
        pl.Series("rv_onset_pct_7d", pct))
    for m in METRICS:
        med = np.full(len(ev_i), np.nan)
        enough = np.isfinite(ctrl[m]).sum(1) >= 5
        if enough.any():
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med[enough] = np.nanmedian(ctrl[m][enough], axis=1)
        with np.errstate(all="ignore"):
            ratio = ev[m] / med
        out = out.with_columns(pl.Series(m, ev[m]), pl.Series(f"{m}_ctrl", med), pl.Series(f"{m}_ratio", ratio))
    return out


def summarise(df: pl.DataFrame) -> str:
    def block(d: pl.DataFrame, label: str) -> list[str]:
        cells = [label, str(d.height)]
        for m in METRICS:
            r = d[f"{m}_ratio"].drop_nulls().drop_nans()
            cells.append(f"{r.median():.2f} ({(r > 1).mean() * 100:.0f}%)" if r.len() else "")
        p = d["rv_onset_pct_7d"].drop_nulls().drop_nans()
        cells.append(f"{(p < 0.5).mean() * 100:.0f}%" if p.len() else "")
        return ["| " + " | ".join(cells) + " |"]

    lines = ["# Does a stress event matter? (auto-generated by pipeline/03d_event_impact.py)", "",
             "Each cell: median of (event value / matched calm value) over the 30 min after the",
             "event starts, and in brackets the share of events above 1. Matched calm = same New",
             "York clock time, up to 7 days before/after, no event on the series within 60 min.",
             "Last column: share of events that start while volatility (RV_300s) is BELOW its",
             "median of the previous 7 days (so not simply a volatility spike).", "",
             "| group | events | " + " | ".join(METRICS) + " | calm vol at onset |",
             "|" + "---|" * (len(METRICS) + 3)]
    lines += block(df, "all")
    df = df.with_columns(pl.col("asset").str.split(".").list.get(0).alias("_v"))
    for v in sorted(df["_v"].unique().to_list()):
        lines += block(df.filter(pl.col("_v") == v), v)
    lines += block(df.filter(pl.col("scheduled")), "scheduled times")
    lines += block(df.filter(~pl.col("scheduled")), "unscheduled")
    lines += block(df.filter(pl.col("duration_s") >= 300), "lasting >= 5 min")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs" / "labels"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    parts = []
    for asset in cfg.assets:
        files = io.list_parquet(io.join(cfg.data_root, cfg.features_dir, asset))
        feats = pl.concat([io.read_parquet(f, columns=COLS, only_existing=True) for f in files],
                          how="diagonal_relaxed")
        all_ev = io.read_parquet(io.join(cfg.data_root, cfg.events_dir, f"{asset}.parquet"))
        clean = all_ev.filter(~pl.col("start_censored"))
        if clean.height == 0:
            continue
        res = series_impact(feats, clean, all_ev, cfg.features.bar_seconds)
        parts.append(res)
        print(f"[ok] {asset}: {res.height} events, median spread ratio "
              f"{res['spread_bps_ratio'].drop_nans().median():.2f}", flush=True)
    df = pl.concat(parts)
    df = df.with_columns(pl.Series("scheduled", scheduled_events(df)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / "impact.csv")
    (out / "impact.md").write_text(summarise(df))
    print((out / "impact.md").read_text())


if __name__ == "__main__":
    main()
