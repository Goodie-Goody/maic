"""Part B of docs/results/FRESH_DAYS_DESIGN.md: crypto-lob-stream vs CryptoHFTData.

Compares, per series, the features the frozen pipeline built from each source
over 8-13 Dec 2026 (minutes known in both), against the thresholds fixed in
the design before any result was seen:

  B1  2-bp depth per minute: Spearman >= 0.95 and median |relative diff| <= 5%
  B2  trade count per minute: Spearman >= 0.99
  B3  stress events with CryptoHFTData's stress line for both: >= 90% of
      CryptoHFTData events matched (start within 2 min) in ours, and >= 90%
      the other way
  B4  frozen XGBoost warning scores: run after Part A trains the December
      model (--b4 MODEL_DIR, not yet wired; reported as "pending")

Each series: agrees (all run checks pass) / partly / disagrees (none pass).
Also reported: minutes known in one source but not the other, both ways.

    python pipeline/17b_source_check.py --config configs/v2_base.yaml \\
        --chft-root gs://maic-v2-data/maic_v2 --lob-root gs://maic-v2-data/lobstream_v2
Writes docs/results/source_check/compare.csv and SUMMARY.md.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maic import io  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.labels import events as ev_mod  # noqa: E402

OUT = REPO / "docs" / "results" / "source_check"
LO = datetime(2026, 12, 8, tzinfo=timezone.utc)
HI = datetime(2026, 12, 14, tzinfo=timezone.utc)
SERIES = [f"{v}.{s}" for v in ("binance", "bybit", "okx") for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
MATCH_MIN = 2
VALID = 0.9
# thresholds fixed in FRESH_DAYS_DESIGN.md (commit 7e40fd5, 11 Dec 2026)
B1_RHO, B1_MED, B2_RHO, B3_SHARE = 0.95, 0.05, 0.99, 0.90


def read_feats(root: str, features_dir: str, sid: str, months: list[str], cols: list[str]) -> pl.DataFrame:
    files = [io.join(root, features_dir, sid, f"{m}.parquet") for m in months]
    parts = [io.read_parquet(f, columns=cols, only_existing=True) for f in files if io.exists(f)]
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts, how="vertical_relaxed").sort("time").unique("time", keep="last", maintain_order=True)


def spearman(a: pl.Series, b: pl.Series) -> float:
    df = pl.DataFrame({"a": a, "b": b}).drop_nulls().filter(pl.col("a").is_finite() & pl.col("b").is_finite())
    if df.height < 30:
        return float("nan")
    return df.select(pl.corr("a", "b", method="spearman")).item()


def events_with_line(feats, ecfg, bar, sid, line=None):
    """Clean events from the frozen event rule. line: {epoch_s: threshold} to use
    instead of the series' own past (CryptoHFTData's line, applied to ours)."""
    if feats.is_empty():
        return pl.DataFrame(), {}
    captured = {}
    real = ev_mod.causal_threshold

    def patched(times, values, *a, **k):
        t = times.astype("datetime64[s]").astype(np.int64)
        if line is None:
            thr = real(times, values, *a, **k)
            captured.update(zip(t.tolist(), thr.tolist()))
            return thr
        return np.array([line.get(int(x), np.nan) for x in t], dtype=float)

    ev_mod.causal_threshold = patched
    try:
        _, evs = ev_mod.stress_labels(feats, ecfg, bar, usable_months=None, asset=sid)
    finally:
        ev_mod.causal_threshold = real
    if evs.height:
        evs = evs.filter(~pl.col("start_censored") & (pl.col("start") >= LO) & (pl.col("start") < HI))
    return evs, captured


def matched(a: pl.DataFrame, b: pl.DataFrame) -> int:
    if a.is_empty() or b.is_empty():
        return 0
    bs = np.sort(b["start"].dt.epoch("s").to_numpy())
    n = 0
    for s in a["start"].dt.epoch("s").to_numpy():
        i = np.searchsorted(bs, s)
        n += any(abs(s - bs[j]) <= MATCH_MIN * 60 for j in (i - 1, i) if 0 <= j < bs.size)
    return n


def check_series(cfg, args, sid) -> dict:
    ecfg, bar = cfg.events, cfg.features.bar_seconds
    m = ecfg.measure
    cols = ["time", m, "qc_book_valid_frac", "n_buy", "n_sell"]
    chft = read_feats(args.chft_root, cfg.features_dir, sid, ["2026-11", "2026-12"], cols)
    lob = read_feats(args.lob_root, cfg.features_dir, sid, ["2026-12"], cols)
    row = {"series": sid}
    if chft.is_empty() or lob.is_empty():
        row["verdict"] = "no data (" + ("CryptoHFTData" if chft.is_empty() else "crypto-lob-stream") + " features missing)"
        return row
    win = lambda df: df.filter((pl.col("time") > LO) & (pl.col("time") <= HI))  # noqa: E731
    ok = lambda p: (pl.col(f"qc_book_valid_frac{p}").fill_null(0) >= VALID) & pl.col(f"{m}{p}").is_finite()  # noqa: E731
    j = win(chft).join(win(lob), on="time", how="full", suffix="_lob", coalesce=True)
    j = j.with_columns(ok("").fill_null(False).alias("k_c"), ok("_lob").fill_null(False).alias("k_l"))
    both = j.filter(pl.col("k_c") & pl.col("k_l"))
    row.update(minutes=j.height, known_both=both.height,
               known_chft_only=int((j["k_c"] & ~j["k_l"]).sum()),
               known_lob_only=int((~j["k_c"] & j["k_l"]).sum()))
    # B1
    rel = ((both[f"{m}_lob"] - both[m]).abs() / both[m].abs().clip(1e-12))
    row["b1_spearman"] = round(spearman(both[m], both[f"{m}_lob"]), 4)
    row["b1_median_rel_diff"] = round(float(rel.median()), 4) if both.height else None
    row["b1_pass"] = bool(row["b1_spearman"] >= B1_RHO and (9 if row["b1_median_rel_diff"] is None else row["b1_median_rel_diff"]) <= B1_MED)
    # B2 (all minutes with trade data in both)
    tc = j.select((pl.col("n_buy") + pl.col("n_sell")).alias("c"),
                  (pl.col("n_buy_lob") + pl.col("n_sell_lob")).alias("l")).drop_nulls()
    row["b2_spearman"] = round(spearman(tc["c"], tc["l"]), 4)
    row["b2_pass"] = bool(row["b2_spearman"] >= B2_RHO)
    # B3: CryptoHFTData's line, applied to both
    ev_c, line = events_with_line(chft, ecfg, bar, sid)
    ev_l, _ = events_with_line(lob, ecfg, bar, sid, line=line)
    mc, ml = matched(ev_c, ev_l), matched(ev_l, ev_c)
    row.update(events_chft=ev_c.height, events_lob=ev_l.height,
               chft_matched_share=round(mc / ev_c.height, 3) if ev_c.height else None,
               lob_matched_share=round(ml / ev_l.height, 3) if ev_l.height else None)
    row["b3_pass"] = bool((row["chft_matched_share"] or 0) >= B3_SHARE and (row["lob_matched_share"] or 0) >= B3_SHARE) \
        if ev_c.height and ev_l.height else (ev_c.height == ev_l.height == 0)
    row["b4"] = "pending (after Part A)"
    passes = [row["b1_pass"], row["b2_pass"], row["b3_pass"]]
    row["verdict"] = "agrees (B1-B3)" if all(passes) else ("disagrees" if not any(passes) else "partly")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v2_base.yaml")
    ap.add_argument("--chft-root", default="gs://maic-v2-data/maic_v2")
    ap.add_argument("--lob-root", default="gs://maic-v2-data/lobstream_v2")
    ap.add_argument("--series", nargs="*", default=SERIES)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rows = []
    for sid in args.series:
        r = check_series(cfg, args, sid)
        print(r, flush=True)
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(OUT / "compare.csv")
    lines = ["# Part B: crypto-lob-stream vs CryptoHFTData, 8-13 Dec 2026", "",
             "Generated by `pipeline/17b_source_check.py`; rules fixed in `docs/results/FRESH_DAYS_DESIGN.md`.",
             "Known incidents in our capture (fixed in advance): restarts 7 Dec ~14:16 and 8 Dec ~19:48 UTC,",
             "collector stall 8 Dec 14:47-15:07 UTC. B4 runs after Part A.", "",
             "| series | known both | only CHFT | only ours | B1 rho | B1 med diff | B2 rho | events CHFT/ours | matched CHFT/ours | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['series']} | {r.get('known_both', '')} | {r.get('known_chft_only', '')} | "
                     f"{r.get('known_lob_only', '')} | {r.get('b1_spearman', '')} | {r.get('b1_median_rel_diff', '')} | "
                     f"{r.get('b2_spearman', '')} | {r.get('events_chft', '')}/{r.get('events_lob', '')} | "
                     f"{r.get('chft_matched_share', '')}/{r.get('lob_matched_share', '')} | {r['verdict']} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
