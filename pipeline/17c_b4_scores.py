"""Part B, check B4: the frozen XGBoost model's warning scores on both sources.

Design: docs/results/FRESH_DAYS_DESIGN.md, Part B. Rule (fixed 11 Dec): per series, over
minutes known in both sources, Spearman of the scores >= 0.90 and warnings at the frozen
cut agree on >= 95% of minutes.

The fresh-days run (Part A) does not store fitted models, so the model is fitted again
exactly as pipeline/04_train.py fits it (same config, data, seed and code path). Before
anything is compared, its CryptoHFTData test scores are checked against the predictions
Part A stored; if they differ, the script stops: it would not be the frozen model.

Model inputs for our source (decided 15 Dec 2026, before B4 was run; ITERATIONS.md):
our capture starts on 7 Dec, but the inputs compare each value with its own past week, and
the model and stress line need history. So, as in a live run, each series is
CryptoHFTData's history up to 8 Dec 00:00 UTC followed by our minutes from 8 Dec; labels and
the stress line are CryptoHFTData's (as for B3). Binance and Bybit use the development model
(configs/fresh/dev_xgboost_both_rel.yaml); OKX the transfer model trained on Binance and
Bybit (configs/fresh/okx_xgboost_both_rel.yaml), as in Part A.

    python pipeline/17c_b4_scores.py --lob-root gs://maic-v2-data/lobstream_v2
Writes docs/results/source_check/b4.csv and B4.md.
"""

from __future__ import annotations

import argparse
import gc
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from maic import io  # noqa: E402
from maic.baselines import fit_cut  # noqa: E402
from maic.config import load_config  # noqa: E402
from maic.experiment import (FEATURE_LINE_MEASURE, LABEL_SIDE_COLUMNS, _locked, _read_table,  # noqa: E402
                             add_clock_features, add_relative_features, apply_lock_box,
                             feature_columns, fix_known_feature_issues, load_dataset, needed_columns)
from maic.models import make_model  # noqa: E402
from maic.splits import make_folds, split  # noqa: E402

WIN_LO = datetime(2026, 12, 8, tzinfo=timezone.utc)
WIN_HI = datetime(2026, 12, 14, tzinfo=timezone.utc)
B4_RHO, B4_AGREE = 0.90, 0.95
CONFIGS = {"dev": "configs/fresh/dev_xgboost_both_rel.yaml", "okx": "configs/fresh/okx_xgboost_both_rel.yaml"}
OUT = REPO / "docs" / "results" / "source_check"


def prepare(cfg, df):
    """Model inputs, as run_experiment builds them."""
    if "clock" in cfg.feature_groups:
        df = add_clock_features(df)
    if "relative" in cfg.feature_groups:
        df = add_relative_features(df, set(cfg.feature_groups), FEATURE_LINE_MEASURE, cfg.features.bar_seconds)
    return df


def test_rows(cfg, df, fold):
    _, test = split(df, fold)
    if cfg.test_venues is not None:
        test = test.filter(pl.col("venue").is_in(cfg.test_venues))
    return test.drop_nulls([cfg.label_column])


def X(d, cols):
    """Same values as run_experiment's X (non-finite -> NaN), without a second copy."""
    v = d.select(cols).to_numpy().astype(np.float64)
    v[~np.isfinite(v)] = np.nan
    return v


def fit_frozen(cfg):
    """The model and warning cut of pipeline/04_train.py for this config (one fold)."""
    print(f"{cfg.name}: loading training data ...", flush=True)
    raw = apply_lock_box(cfg, load_dataset(cfg, needed_columns(cfg)))
    print(f"{cfg.name}: {raw.height:,} rows; building inputs and fitting ...", flush=True)
    df = prepare(cfg, raw)
    cols = feature_columns(cfg, df)
    folds = make_folds(cfg.split.folds, cfg.events.horizon_minutes, cfg.split.embargo_minutes)
    assert len(folds) == 1, "fresh-days configs have one fold"
    fold = folds[0]
    train, _ = split(df, fold)
    if cfg.train_venues is not None:
        train = train.filter(pl.col("venue").is_in(cfg.train_venues))
    train = train.drop_nulls([cfg.label_column])
    val_start = fold.train_cut - timedelta(days=cfg.validation_days)
    gap = timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
    inner = train.filter(pl.col("time") <= val_start - gap)
    val = train.filter(pl.col("time") > val_start)
    if inner.is_empty() or val.is_empty() or inner[cfg.label_column].sum() == 0:
        inner, val = train, train
    del train
    yin = inner[cfg.label_column].to_numpy()
    pos = max(yin.sum(), 1)
    model = make_model(cfg.model.name, cfg.model.params, cfg.model.seed, pos_weight=float((len(yin) - pos) / pos))
    xin = X(inner, cols)
    del inner
    model.fit(xin, yin)
    del xin
    gc.collect()
    cut = fit_cut(model.predict_proba(X(val, cols))[:, 1], val[cfg.label_column].to_numpy())
    del val
    test = test_rows(cfg, df, fold)
    test = test.with_columns(pl.Series("prob", model.predict_proba(X(test, cols))[:, 1]))
    return model, cut, cols, raw, fold, test


def check_reproduced(cfg, test):
    p = io.join(cfg.results_dir, cfg.name, f"fold_{1}", "predictions.parquet")
    if not io.exists(p):
        sys.exit(f"Part A predictions not found at {p}: cannot confirm this is the frozen model")
    a = io.read_parquet(p).select("asset", "time", pl.col("prob").alias("prob_a"))
    j = test.select("asset", "time", "prob").join(a, on=["asset", "time"], how="inner")
    diff = float((j["prob"] - j["prob_a"]).abs().max()) if j.height else float("nan")
    if j.height != a.height or j.height != test.height or not diff < 1e-9:
        sys.exit(f"{cfg.name}: refit does not reproduce Part A (rows {j.height}/{a.height}/{test.height}, "
                 f"max difference {diff}); stopping")
    print(f"{cfg.name}: refit reproduces Part A's {a.height:,} test scores exactly (max diff {diff:.1e})", flush=True)


def lob_frame(cfg, raw, lob_root):
    """CryptoHFTData history to 8 Dec, then our features; CryptoHFTData labels throughout."""
    cols = needed_columns(cfg)
    want = None if cols is None else sorted({"time", "asset", "venue", "symbol", *cols})
    lab_cols = [c for c in raw.columns if c in LABEL_SIDE_COLUMNS]
    parts = []
    for asset in cfg.assets:
        if _locked(cfg, asset) or asset not in raw["asset"].unique().to_list():
            continue
        f = fix_known_feature_issues(_read_table(lob_root, cfg.features_dir, asset, want))
        if "venue" not in f.columns:
            f = f.with_columns(pl.lit(asset.split(".")[0]).alias("venue"))
        f = f.filter((pl.col("time") > WIN_LO) & (pl.col("time") <= WIN_HI))
        mine = raw.filter(pl.col("asset") == asset)
        lab = mine.select(["time", "asset", *lab_cols])
        if "asset_id" in mine.columns:
            f = f.with_columns(pl.lit(mine["asset_id"][0]).cast(mine.schema["asset_id"]).alias("asset_id"))
        ours = f.join(lab, on=["asset", "time"], how="inner")
        parts += [mine.filter(pl.col("time") <= WIN_LO), ours]
    return pl.concat(parts, how="diagonal_relaxed").sort("asset", "time")


def compare(cfg, cut, test_c, test_l):
    rows = []
    c = test_c.filter((pl.col("time") > WIN_LO) & (pl.col("time") <= WIN_HI)).select("asset", "time", "prob")
    j = c.join(test_l.select("asset", "time", pl.col("prob").alias("prob_l")), on=["asset", "time"], how="inner")
    for (asset,), g in sorted(j.partition_by("asset", as_dict=True).items()):
        a, b = g["prob"].to_numpy(), g["prob_l"].to_numpy()
        rho = float(spearmanr(a, b).statistic)
        agree = float(np.mean((a >= cut) == (b >= cut)))
        rows.append({"series": asset, "model": cfg.name, "minutes": g.height,
                     "minutes_chft_only": c.filter(pl.col("asset") == asset).height - g.height,
                     "b4_spearman": round(rho, 4), "b4_warning_agreement": round(agree, 4),
                     "warnings_chft": int((a >= cut).sum()), "warnings_ours": int((b >= cut).sum()),
                     "cut": round(cut, 6), "b4_pass": bool(rho >= B4_RHO and agree >= B4_AGREE)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lob-root", default="gs://maic-v2-data/lobstream_v2")
    args = ap.parse_args()
    rows = []
    for key, path in CONFIGS.items():
        cfg = load_config(REPO / path)
        model, cut, cols, raw, fold, test_c = fit_frozen(cfg)
        check_reproduced(cfg, test_c)
        print(f"{cfg.name}: scoring our source ...", flush=True)
        lob = prepare(cfg, lob_frame(cfg, raw, args.lob_root))
        test_l = test_rows(cfg, lob, fold).filter((pl.col("time") > WIN_LO) & (pl.col("time") <= WIN_HI))
        test_l = test_l.with_columns(pl.Series("prob", model.predict_proba(X(test_l, cols))[:, 1]))
        rows += compare(cfg, cut, test_c, test_l)
        del model, raw, lob, test_c, test_l
        gc.collect()
        print("\n".join(f"  {r['series']}: rho {r['b4_spearman']}, agreement {r['b4_warning_agreement']}, "
                        f"pass {r['b4_pass']}" for r in rows if r["model"] == cfg.name), flush=True)
    b4 = pl.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    b4.write_csv(OUT / "b4.csv")
    b13 = pl.read_csv(OUT / "compare.csv")
    lines = ["# Part B, check B4: frozen XGBoost warning scores, 8-13 Dec 2026", "",
             "Generated by `pipeline/17c_b4_scores.py`; rule fixed in `docs/results/FRESH_DAYS_DESIGN.md`",
             f"(Spearman >= {B4_RHO} and warnings agree on >= {B4_AGREE:.0%} of minutes). The refitted models",
             "reproduce Part A's stored test scores exactly. Our source: CryptoHFTData history to 8 Dec,",
             "then our minutes; CryptoHFTData labels and stress line for both.", "",
             "| series | model | minutes | Spearman | warnings agree | warnings CHFT/ours | B4 | B1-B3 | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        prev = b13.filter(pl.col("series") == r["series"])
        p13 = [bool(prev[c][0]) for c in ("b1_pass", "b2_pass", "b3_pass")] if prev.height else []
        allp = p13 + [r["b4_pass"]]
        verdict = "agrees" if all(allp) else ("disagrees" if not any(allp) else "partly")
        lines.append(f"| {r['series']} | {r['model'].replace('_xgboost_both_rel', '')} | {r['minutes']:,} | "
                     f"{r['b4_spearman']} | {r['b4_warning_agreement']:.2%} | {r['warnings_chft']}/{r['warnings_ours']} | "
                     f"{'pass' if r['b4_pass'] else 'fail'} | {sum(p13)}/3 | {verdict} |")
    (OUT / "B4.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'b4.csv'} and {OUT / 'B4.md'}")


if __name__ == "__main__":
    main()
