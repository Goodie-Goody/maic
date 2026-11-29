"""
11d_walkforward_causal_external_validation.py

Tier 2 only: Cohen's kappa against the three genuinely independent external
validators (price drawdown, documented crisis timestamps, cross-asset
simultaneous stress), comparing global Viterbi labels against the fully-
causal walk-forward labels from 05d_walkforward_causal_filter.py.

WHY TIER 2 ONLY

Tier 1 (proportion z-tests) doesn't have the power to distinguish well-
calibrated labels from degenerate/miscalibrated ones here -- 11c already
showed 05c's causal-filtered labels hit 11/11 significant at p<0.01, and
with millions of bars, almost any elevation clears significance easily.
The paper's own Section 4.4.2 acknowledges the same limitation for global's
z-tests (serial dependence inflates significance). Kappa against
validators the HMM never saw is what actually discriminates a labeler
that tracks real, independently-recognizable stress from one that's just
firing a lot -- which is exactly how the original paper distinguishes
local from global HMMs. This mirrors that logic for the walk-forward
causal labels specifically.

REUSE, NOT DUPLICATION

Same as 11c: cohens_kappa, kappa_label, build_crisis_timestamp_binary,
build_drawdown_binary, load_parquets_by_windows, and the fold constants
are imported directly from 11b_crisis_validation_full.py, not hand-copied.

STRUCTURAL NOTE

05d's labels are fold-organized (v2/labels_walkforward_causal/fold_{n}/),
since a genuinely different HMM was fit per fold -- unlike 05c's causal-
filtered labels, which are one continuous series from a single global fit.
This loading uses the same per-fold-subfolder pattern 11b already uses for
local HMM labels, not 11c's simpler single-series pattern.

OUTPUT

global_vs_walkforward_causal_kappa.csv -- same schema as 11c's Tier 2
output, with hmm_type values "global" / "walkforward_causal".

Usage:
    python3 scripts/11d_walkforward_causal_external_validation.py
"""

import sys
import os
import importlib.util
import logging

import numpy as np
import polars as pl
from google.cloud import storage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from config import BUCKET, ASSETS

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(REPO_ROOT, "gcp-key.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_sibling(filename, module_name):
    """Scripts starting with a digit can't be imported normally."""
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(SCRIPT_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tv = load_sibling("11b_crisis_validation_full.py", "tier_validators")

CRISIS_EVENTS               = tv.CRISIS_EVENTS
FOLD_TEST_WINDOWS           = tv.FOLD_TEST_WINDOWS
FOLD_TRAIN_WINDOWS          = tv.FOLD_TRAIN_WINDOWS
FOLD_CRISIS_LABEL           = tv.FOLD_CRISIS_LABEL
cohens_kappa                 = tv.cohens_kappa
kappa_label                  = tv.kappa_label
build_crisis_timestamp_binary = tv.build_crisis_timestamp_binary
build_drawdown_binary        = tv.build_drawdown_binary
load_parquets_by_windows     = tv.load_parquets_by_windows

GLOBAL_LABELS_PREFIX = "v2/labels/"
WALKFORWARD_CAUSAL_PREFIX = "v2/labels_walkforward_causal/"  # must match 05d's OUTPUT_PREFIX
OUTPUT_DIR = REPO_ROOT


def run_tier2_walkforward_causal(bucket):
    """
    Mirrors 11b's run_tier2 / 11c's run_tier2_causal exactly, comparing
    global vs. walkforward_causal instead. Only the label source and its
    fold-subfolder path construction differ.
    """
    logger.info("\n" + "=" * 60)
    logger.info("TIER 2: GLOBAL vs WALKFORWARD-CAUSAL -- EXTERNAL VALIDATOR COMPARISON")
    logger.info("=" * 60)
    logger.info(
        "  Validators used (all genuinely independent of HMM training):\n"
        "    1. Price drawdown     — HMM never saw raw price levels\n"
        "    2. Crisis timestamps  — externally documented events\n"
        "    3. Cross-asset stress — HMM fitted per-asset independently\n"
        "  NOTE: RV, OFI, Kyle_lambda, intensity excluded — all HMM inputs"
    )

    kappa_rows = []

    for fold_n, test_window in FOLD_TEST_WINDOWS.items():
        crisis_label = FOLD_CRISIS_LABEL[fold_n]
        fold_event = next((e for e in CRISIS_EVENTS if e.get("fold") == fold_n), None)
        wfc_prefix = f"{WALKFORWARD_CAUSAL_PREFIX}fold_{fold_n}/"

        logger.info(f"\n  Fold {fold_n} | {test_window} | [{crisis_label}]")

        _preceding_window_end = FOLD_TRAIN_WINDOWS[fold_n][-1][1]
        pre_start = f"{_preceding_window_end[:4]}-{int(_preceding_window_end[5:])-1:02d}-01" \
            if int(_preceding_window_end[5:]) > 1 else \
            f"{int(_preceding_window_end[:4])-1}-12-01"
        pre_end = f"{_preceding_window_end}-28"
        logger.info(f"  Drawdown baseline: {pre_start} -> {pre_end}")

        global_stress_by_asset = {}
        wfc_stress_by_asset = {}

        for asset in ASSETS:
            logger.info(f"\n    [{asset}]")

            global_df = load_parquets_by_windows(bucket, asset, GLOBAL_LABELS_PREFIX, [test_window])
            if global_df is None or global_df.is_empty():
                logger.warning(f"    No global labels — skipping")
                continue
            global_stress = (global_df["label"].to_numpy() == 2).astype(int)
            global_stress_by_asset[asset] = global_stress
            n_global = len(global_stress)

            wfc_df = load_parquets_by_windows(bucket, asset, wfc_prefix, [test_window])
            has_wfc = wfc_df is not None and not wfc_df.is_empty()
            if has_wfc:
                wfc_stress = (wfc_df["label"].to_numpy() == 2).astype(int)
                wfc_stress_by_asset[asset] = wfc_stress
                n_wfc = len(wfc_stress)
            else:
                logger.warning(f"    No walkforward-causal labels for Fold {fold_n} "
                                f"(expected for SOL Fold 1 -- no pre-listing training data)")

            # --- VALIDATOR 1: Price Drawdown ---
            drawdown_binary, _ = build_drawdown_binary(bucket, asset, test_window, pre_start, pre_end)
            if drawdown_binary is None:
                logger.warning(f"    Price drawdown: no data for {asset} Fold {fold_n}")
            if drawdown_binary is not None and len(drawdown_binary) > 0:
                n_align = min(n_global, len(drawdown_binary))
                kappa_g, agree_g = cohens_kappa(global_stress[:n_align], drawdown_binary[:n_align])
                kappa_rows.append({
                    "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                    "hmm_type": "global", "validator": "price_drawdown",
                    "hmm_stress_pct": round(global_stress.mean() * 100, 2),
                    "validator_stress_pct": round(drawdown_binary.mean() * 100, 2),
                    "n_bars": n_align, "cohens_kappa": kappa_g,
                    "agreement_pct": agree_g, "kappa_interp": kappa_label(kappa_g),
                })
                logger.info(f"    Drawdown validator  — global κ={kappa_g:.3f} ({kappa_label(kappa_g)})")

                if has_wfc:
                    n_align_w = min(n_wfc, len(drawdown_binary))
                    kappa_w, agree_w = cohens_kappa(wfc_stress[:n_align_w], drawdown_binary[:n_align_w])
                    kappa_rows.append({
                        "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                        "hmm_type": "walkforward_causal", "validator": "price_drawdown",
                        "hmm_stress_pct": round(wfc_stress.mean() * 100, 2),
                        "validator_stress_pct": round(drawdown_binary.mean() * 100, 2),
                        "n_bars": n_align_w, "cohens_kappa": kappa_w,
                        "agreement_pct": agree_w, "kappa_interp": kappa_label(kappa_w),
                    })
                    logger.info(f"    Drawdown validator  — walkforward_causal κ={kappa_w:.3f} ({kappa_label(kappa_w)})")

            # --- VALIDATOR 2: Crisis Timestamp Binary ---
            if fold_event is not None and asset in fold_event["assets"]:
                ts_binary = build_crisis_timestamp_binary(
                    n_global, global_df["time"], fold_event["onset"], fold_event["crisis_end"])
                if ts_binary.sum() > 0:
                    kappa_g, agree_g = cohens_kappa(global_stress, ts_binary)
                    kappa_rows.append({
                        "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                        "hmm_type": "global", "validator": "crisis_timestamp",
                        "hmm_stress_pct": round(global_stress.mean() * 100, 2),
                        "validator_stress_pct": round(ts_binary.mean() * 100, 2),
                        "n_bars": n_global, "cohens_kappa": kappa_g,
                        "agreement_pct": agree_g, "kappa_interp": kappa_label(kappa_g),
                    })
                    logger.info(f"    Timestamp validator — global κ={kappa_g:.3f} ({kappa_label(kappa_g)})")

                    if has_wfc and wfc_df is not None:
                        ts_binary_w = build_crisis_timestamp_binary(
                            n_wfc, wfc_df["time"], fold_event["onset"], fold_event["crisis_end"])
                        kappa_w, agree_w = cohens_kappa(wfc_stress, ts_binary_w)
                        kappa_rows.append({
                            "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                            "hmm_type": "walkforward_causal", "validator": "crisis_timestamp",
                            "hmm_stress_pct": round(wfc_stress.mean() * 100, 2),
                            "validator_stress_pct": round(ts_binary_w.mean() * 100, 2),
                            "n_bars": n_wfc, "cohens_kappa": kappa_w,
                            "agreement_pct": agree_w, "kappa_interp": kappa_label(kappa_w),
                        })
                        logger.info(f"    Timestamp validator — walkforward_causal κ={kappa_w:.3f} ({kappa_label(kappa_w)})")

        # --- VALIDATOR 3: Cross-Asset Simultaneous Stress ---
        if len(global_stress_by_asset) >= 2:
            assets_present = list(global_stress_by_asset.keys())
            n_min = min(len(v) for v in global_stress_by_asset.values())
            any_stress = np.any(
                np.stack([v[:n_min] for v in global_stress_by_asset.values()]), axis=0
            ).astype(int)

            for asset in assets_present:
                g_stress = global_stress_by_asset[asset][:n_min]
                kappa_g, agree_g = cohens_kappa(g_stress, any_stress)
                kappa_rows.append({
                    "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                    "hmm_type": "global", "validator": "crossasset_simultaneous",
                    "hmm_stress_pct": round(g_stress.mean() * 100, 2),
                    "validator_stress_pct": round(any_stress.mean() * 100, 2),
                    "n_bars": n_min, "cohens_kappa": kappa_g,
                    "agreement_pct": agree_g, "kappa_interp": kappa_label(kappa_g),
                })

                if asset in wfc_stress_by_asset:
                    w_stress = wfc_stress_by_asset[asset]
                    n_align = min(len(w_stress), len(any_stress))
                    kappa_w, agree_w = cohens_kappa(w_stress[:n_align], any_stress[:n_align])
                    kappa_rows.append({
                        "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                        "hmm_type": "walkforward_causal", "validator": "crossasset_simultaneous",
                        "hmm_stress_pct": round(w_stress.mean() * 100, 2),
                        "validator_stress_pct": round(any_stress.mean() * 100, 2),
                        "n_bars": n_align, "cohens_kappa": kappa_w,
                        "agreement_pct": agree_w, "kappa_interp": kappa_label(kappa_w),
                    })

            logger.info(f"\n    Cross-asset validator computed for {assets_present} (Fold {fold_n})")

    if not kappa_rows:
        logger.warning("  No kappa rows computed — check GCS connectivity")
        return None

    kappa_df = pl.DataFrame(kappa_rows).sort(["fold", "asset", "hmm_type", "validator"])
    kappa_df.write_csv(os.path.join(OUTPUT_DIR, "global_vs_walkforward_causal_kappa.csv"))
    logger.info(f"\n  CSV saved: global_vs_walkforward_causal_kappa.csv")

    logger.info("\n" + "=" * 80)
    logger.info("GLOBAL vs WALKFORWARD-CAUSAL — KAPPA AGAINST EXTERNAL VALIDATORS")
    logger.info("=" * 80)
    logger.info(
        f"  {'F':<3} {'Asset':<10} {'Validator':<26} "
        f"{'Global κ':<10} {'WFC κ':<10} "
        f"{'Global interp':<18} {'WFC interp'}"
    )
    logger.info("  " + "-" * 88)

    for fold_n in FOLD_TEST_WINDOWS:
        fold_data = kappa_df.filter(pl.col("fold") == fold_n)
        if fold_data.is_empty():
            continue
        logger.info(f"  --- Fold {fold_n}: {FOLD_CRISIS_LABEL[fold_n]} ---")
        for asset in ASSETS:
            for validator in ["price_drawdown", "crisis_timestamp", "crossasset_simultaneous"]:
                g = fold_data.filter(
                    (pl.col("asset") == asset) & (pl.col("hmm_type") == "global") &
                    (pl.col("validator") == validator))
                w = fold_data.filter(
                    (pl.col("asset") == asset) & (pl.col("hmm_type") == "walkforward_causal") &
                    (pl.col("validator") == validator))
                if g.is_empty() and w.is_empty():
                    continue
                g_k = f"{g['cohens_kappa'][0]:.3f}" if len(g) > 0 else "N/A"
                w_k = f"{w['cohens_kappa'][0]:.3f}" if len(w) > 0 else "no data"
                g_i = g["kappa_interp"][0] if len(g) > 0 else "N/A"
                w_i = w["kappa_interp"][0] if len(w) > 0 else "no data"
                logger.info(
                    f"  {fold_n:<3} {asset:<10} {validator:<26} "
                    f"{g_k:<10} {w_k:<10} {g_i:<18} {w_i}"
                )

    return kappa_df


def main():
    client = storage.Client()
    bucket = client.bucket(BUCKET)

    if not bucket.blob("v2/pipeline_markers/05d_walkforward_causal_filter.done").exists():
        logger.error(
            "05d_walkforward_causal_filter.py hasn't been run yet -- no "
            "walkforward-causal labels to validate. Run that first."
        )
        return

    output_path = os.path.join(OUTPUT_DIR, "global_vs_walkforward_causal_kappa.csv")
    if os.path.exists(output_path):
        logger.info("Output already exists locally -- skipping. "
                     "Delete global_vs_walkforward_causal_kappa.csv to force a rerun.")
        return

    logger.info("=" * 60)
    logger.info("11d_walkforward_causal_external_validation.py -- Tier 2")
    logger.info("=" * 60)

    run_tier2_walkforward_causal(bucket)

    logger.info("\n" + "=" * 60)
    logger.info("Tier 2 complete for walkforward-causal labels.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()