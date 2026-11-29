"""
11c_causal_filtered_external_validation.py

Applies the SAME three-tier external validation framework from
11b_crisis_validation_full.py to the causal-filtered labels produced by
05c_causal_hmm_filter.py, alongside the existing global Viterbi labels.

WHY THIS SCRIPT EXISTS

11a's local-HMM experiment (walk-forward refitting + local Viterbi
decoding, essentially Protocol A from the leakage-safety framework) showed
real instability -- 6.0% to 94.3% stress rates for identical periods. That
is genuine evidence against THAT specific causal alternative. It is not
automatically evidence against every causal alternative.

05c implements a structurally different causal approach: forward filtering
(Protocol C), using the SAME already-fitted global HMM, only changing the
decoding method from a full discrete Viterbi path to a per-step filtered
posterior. This script runs that alternative through the identical
external validation the paper already applies to global vs. local, so the
comparison is genuinely apples-to-apples -- same crisis events, same
external validators, same statistical tests, same code.

This is built to give a real answer, not a predetermined one. If
causal-filtered labels validate comparably to global Viterbi, that is a
materially stronger result than what the paper currently has -- it would
mean a genuinely leakage-free labeling approach exists. If they validate
worse, that becomes a second piece of evidence (alongside 11a's local-HMM
result) that global Viterbi's look-ahead is a defensible, evidence-tested
tradeoff rather than an unexamined one. Both outcomes are real findings.

REUSE, NOT DUPLICATION

The validator functions here (cohens_kappa, proportion_z_test,
compute_price_drawdown, load_parquets_by_date, etc.) are imported directly
from 11b_crisis_validation_full.py, not hand-copied. Only the orchestration
-- which label prefix to load, how to present global vs causal-filtered
side by side -- is new. This is deliberate: two independently-typed
implementations of the same statistical test is exactly the kind of thing
that caused real bugs earlier in this project (see feature_formulas.py and
its docstring for the fuller version of that lesson).

SCOPE OF THIS FILE (Tier 1 only)

This is being built incrementally and verified at each step, not as one
large unverified script -- the same pattern used throughout this project's
hardening. Tier 1 (known crisis validation: proportion z-tests + cross-
asset simultaneous stress) is implemented here. Tier 2 (Cohen's kappa vs.
three independent external validators) and Tier 3 (silent event discovery)
are natural next additions to this same file once Tier 1 is confirmed
sound.

OUTPUT

crisis_validation_summary_causal.csv, crisis_validation_stats_causal.csv,
crisis_validation_crossasset_causal.csv -- same schema as 11b's Tier 1
outputs, with an added label_source column (global / causal_filtered) so
both can be directly compared or combined in analysis.

Usage:
    python3 scripts/11c_causal_filtered_external_validation.py
"""

import sys
import os
import importlib.util
import logging

import numpy as np
import polars as pl

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from google.cloud import storage
from config import BUCKET, ASSETS

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(REPO_ROOT, "gcp-key.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# 11b_crisis_validation_full.py starts with a digit -- can't `import` it
# normally. Load it by path and reuse its validated primitive functions
# directly, rather than hand-copying the statistical tests.
_spec = importlib.util.spec_from_file_location(
    "tier_validators", os.path.join(SCRIPT_DIR, "11b_crisis_validation_full.py")
)
tv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tv)

CRISIS_EVENTS           = tv.CRISIS_EVENTS
PRE_CRISIS_DAYS         = tv.PRE_CRISIS_DAYS
POST_CRISIS_START_DAYS  = tv.POST_CRISIS_START_DAYS
POST_CRISIS_END_DAYS    = tv.POST_CRISIS_END_DAYS
offset_date             = tv.offset_date
load_parquets_by_date   = tv.load_parquets_by_date
stress_rates            = tv.stress_rates
proportion_z_test       = tv.proportion_z_test

# Tier 2 additions
FOLD_TEST_WINDOWS          = tv.FOLD_TEST_WINDOWS
FOLD_TRAIN_WINDOWS         = tv.FOLD_TRAIN_WINDOWS
FOLD_CRISIS_LABEL          = tv.FOLD_CRISIS_LABEL
DRAWDOWN_THRESHOLD_PCT     = tv.DRAWDOWN_THRESHOLD_PCT
cohens_kappa               = tv.cohens_kappa
kappa_label                = tv.kappa_label
build_crisis_timestamp_binary = tv.build_crisis_timestamp_binary
build_drawdown_binary       = tv.build_drawdown_binary
load_parquets_by_windows    = tv.load_parquets_by_windows

GLOBAL_LABELS_PREFIX = "v2/labels/"
CAUSAL_LABELS_PREFIX = "v2/labels_causal_filtered/"  # must match 05c's OUTPUT_PREFIX
OUTPUT_DIR = REPO_ROOT


def run_tier1_for_source(bucket, label_prefix, label_source_name):
    """
    Runs 11b's exact Tier 1 methodology (proportion z-test, crisis vs
    pre-crisis baseline, cross-asset simultaneous stress) against
    whichever label set label_prefix points to. Called once for global
    Viterbi labels, once for causal-filtered labels -- identical logic,
    different input, so the comparison is genuinely apples-to-apples.
    """
    summary_rows    = []
    stats_rows      = []
    crossasset_rows = []

    for event in CRISIS_EVENTS:
        name       = event["name"]
        onset      = event["onset"]
        crisis_end = event["crisis_end"]
        assets     = event["assets"]

        pre_start  = offset_date(onset,      -PRE_CRISIS_DAYS)
        pre_end    = offset_date(onset,      -1)
        post_start = offset_date(crisis_end,  POST_CRISIS_START_DAYS)
        post_end   = offset_date(crisis_end,  POST_CRISIS_END_DAYS)

        logger.info(f"\n  [{label_source_name}] Event: {name}")
        crisis_labels_by_asset = {}

        for asset in assets:
            pre_l  = load_parquets_by_date(bucket, asset, label_prefix, pre_start, pre_end)
            cri_l  = load_parquets_by_date(bucket, asset, label_prefix, onset, crisis_end)
            post_l = load_parquets_by_date(bucket, asset, label_prefix, post_start, post_end)

            pre_r  = stress_rates(pre_l)
            cri_r  = stress_rates(cri_l)
            post_r = stress_rates(post_l)

            if pre_r is None or cri_r is None:
                logger.warning(f"    [{asset}] no {label_source_name} labels for this period -- skipping")
                continue

            summary_rows.extend([
                {"label_source": label_source_name, "event": name, "asset": asset,
                 "period": "pre_crisis", **pre_r},
                {"label_source": label_source_name, "event": name, "asset": asset,
                 "period": "crisis", **cri_r},
            ])
            if post_r:
                summary_rows.append(
                    {"label_source": label_source_name, "event": name, "asset": asset,
                     "period": "post_crisis", **post_r}
                )

            z, p_val, sig = proportion_z_test(
                cri_r["stress_pct"] / 100, cri_r["n_bars"],
                pre_r["stress_pct"] / 100, pre_r["n_bars"],
            )
            stats_rows.append({
                "label_source":    label_source_name,
                "event":           name,
                "asset":           asset,
                "baseline_stress": pre_r["stress_pct"],
                "crisis_stress":   cri_r["stress_pct"],
                "elevation_pp":    round(cri_r["stress_pct"] - pre_r["stress_pct"], 2),
                "z_score":         z,
                "p_value":         p_val,
                "significant_p01": sig,
            })

            logger.info(
                f"    [{asset}] pre={pre_r['stress_pct']:.1f}%  "
                f"crisis={cri_r['stress_pct']:.1f}%  z={z}  p={p_val}  sig={sig}"
            )

            if cri_l is not None:
                crisis_labels_by_asset[asset] = cri_l

        if len(crisis_labels_by_asset) >= 2:
            common_df = None
            for asset, df in crisis_labels_by_asset.items():
                # Only select what the cross-asset check actually needs.
                # Global labels are 2 columns (time, label) so this never
                # collided before -- causal-filtered labels also carry
                # prob_calm/prob_elevated/prob_stress, and joining those
                # unrenamed across 3 assets produces duplicate column
                # names polars can't auto-disambiguate past the second join.
                renamed = df.select(["time", "label"]).rename({"label": f"label_{asset}"})
                common_df = renamed if common_df is None else \
                    common_df.join(renamed, on="time", how="inner")

            if common_df is not None and len(common_df) > 0:
                asset_cols = [f"label_{a}" for a in crisis_labels_by_asset]
                all_s = np.all([common_df[c].to_numpy() == 2 for c in asset_cols], axis=0)
                any_s = np.any([common_df[c].to_numpy() == 2 for c in asset_cols], axis=0)
                crossasset_rows.append({
                    "label_source":           label_source_name,
                    "event":                  name,
                    "assets_covered":         ", ".join(crisis_labels_by_asset),
                    "n_bars_aligned":         len(common_df),
                    "all_assets_stress_pct":  round(all_s.mean() * 100, 2),
                    "any_asset_stress_pct":   round(any_s.mean() * 100, 2),
                })
                logger.info(
                    f"    Cross-asset [{label_source_name}]: all={all_s.mean()*100:.1f}%  "
                    f"any={any_s.mean()*100:.1f}%  n_aligned={len(common_df):,}"
                )

    return (
        pl.DataFrame(summary_rows) if summary_rows else pl.DataFrame(),
        pl.DataFrame(stats_rows) if stats_rows else pl.DataFrame(),
        pl.DataFrame(crossasset_rows) if crossasset_rows else pl.DataFrame(),
    )


def run_tier1_comparison(bucket):
    logger.info("\n" + "=" * 60)
    logger.info("TIER 1: KNOWN CRISIS VALIDATION -- GLOBAL vs CAUSAL-FILTERED")
    logger.info("=" * 60)

    g_summary, g_stats, g_crossasset = run_tier1_for_source(
        bucket, GLOBAL_LABELS_PREFIX, "global")
    c_summary, c_stats, c_crossasset = run_tier1_for_source(
        bucket, CAUSAL_LABELS_PREFIX, "causal_filtered")

    summary_df    = pl.concat([g_summary, c_summary]) if not g_summary.is_empty() or not c_summary.is_empty() else pl.DataFrame()
    stats_df      = pl.concat([g_stats, c_stats]) if not g_stats.is_empty() or not c_stats.is_empty() else pl.DataFrame()
    crossasset_df = pl.concat([g_crossasset, c_crossasset]) if not g_crossasset.is_empty() or not c_crossasset.is_empty() else pl.DataFrame()

    if not summary_df.is_empty():
        summary_df.write_csv(os.path.join(OUTPUT_DIR, "crisis_validation_summary_causal.csv"))
    if not stats_df.is_empty():
        stats_df.write_csv(os.path.join(OUTPUT_DIR, "crisis_validation_stats_causal.csv"))
    if not crossasset_df.is_empty():
        crossasset_df.write_csv(os.path.join(OUTPUT_DIR, "crisis_validation_crossasset_causal.csv"))

    logger.info("\n  Tier 1 CSVs saved (global + causal_filtered, side by side).")

    # Immediate, honest headline comparison -- how many events did each
    # label source achieve statistical significance on, at the same
    # p < 0.01 threshold 11b already uses.
    if not stats_df.is_empty():
        for source in ["global", "causal_filtered"]:
            subset = stats_df.filter(pl.col("label_source") == source)
            if subset.is_empty():
                continue
            n_sig = subset.filter(pl.col("significant_p01") == True).shape[0]
            n_total = subset.shape[0]
            logger.info(f"\n  [{source}] significant at p<0.01: {n_sig}/{n_total} event-asset pairs")

    return summary_df, stats_df, crossasset_df


def run_tier2_causal(bucket):
    """
    Mirrors 11b's run_tier2 exactly, comparing global vs. causal_filtered
    instead of global vs. local. Same three validators, same folds, same
    statistics -- only the second label source changes.

    Structural note: local HMM labels are stored per-fold (each fold
    refit its own model on fold-available data), so 11b reconstructs a
    fold-specific path when loading them. Causal-filtered labels are NOT
    fold-dependent -- 05c fits the HMM globally, same as Viterbi, and only
    changes the decoding method -- so loading them is simpler here: one
    continuous series, no fold subfolder needed.
    """
    logger.info("\n" + "=" * 60)
    logger.info("TIER 2: GLOBAL vs CAUSAL-FILTERED -- EXTERNAL VALIDATOR COMPARISON")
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

        logger.info(f"\n  Fold {fold_n} | {test_window} | [{crisis_label}]")

        _preceding_window_end = FOLD_TRAIN_WINDOWS[fold_n][-1][1]
        pre_start = f"{_preceding_window_end[:4]}-{int(_preceding_window_end[5:])-1:02d}-01" \
            if int(_preceding_window_end[5:]) > 1 else \
            f"{int(_preceding_window_end[:4])-1}-12-01"
        pre_end = f"{_preceding_window_end}-28"
        logger.info(f"  Drawdown baseline: {pre_start} -> {pre_end}")

        global_stress_by_asset = {}
        causal_stress_by_asset = {}

        for asset in ASSETS:
            logger.info(f"\n    [{asset}]")

            global_df = load_parquets_by_windows(bucket, asset, GLOBAL_LABELS_PREFIX, [test_window])
            if global_df is None or global_df.is_empty():
                logger.warning(f"    No global labels — skipping")
                continue
            global_stress = (global_df["label"].to_numpy() == 2).astype(int)
            global_stress_by_asset[asset] = global_stress
            n_global = len(global_stress)

            # Causal-filtered: simple load, no fold subfolder needed (see docstring)
            causal_df = load_parquets_by_windows(bucket, asset, CAUSAL_LABELS_PREFIX, [test_window])
            has_causal = causal_df is not None and not causal_df.is_empty()
            if has_causal:
                causal_stress = (causal_df["label"].to_numpy() == 2).astype(int)
                causal_stress_by_asset[asset] = causal_stress
                n_causal = len(causal_stress)
            else:
                logger.warning(f"    No causal-filtered labels for Fold {fold_n}")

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

                if has_causal:
                    n_align_c = min(n_causal, len(drawdown_binary))
                    kappa_c, agree_c = cohens_kappa(causal_stress[:n_align_c], drawdown_binary[:n_align_c])
                    kappa_rows.append({
                        "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                        "hmm_type": "causal_filtered", "validator": "price_drawdown",
                        "hmm_stress_pct": round(causal_stress.mean() * 100, 2),
                        "validator_stress_pct": round(drawdown_binary.mean() * 100, 2),
                        "n_bars": n_align_c, "cohens_kappa": kappa_c,
                        "agreement_pct": agree_c, "kappa_interp": kappa_label(kappa_c),
                    })
                    logger.info(f"    Drawdown validator  — causal κ={kappa_c:.3f} ({kappa_label(kappa_c)})")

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

                    if has_causal and causal_df is not None:
                        ts_binary_c = build_crisis_timestamp_binary(
                            n_causal, causal_df["time"], fold_event["onset"], fold_event["crisis_end"])
                        kappa_c, agree_c = cohens_kappa(causal_stress, ts_binary_c)
                        kappa_rows.append({
                            "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                            "hmm_type": "causal_filtered", "validator": "crisis_timestamp",
                            "hmm_stress_pct": round(causal_stress.mean() * 100, 2),
                            "validator_stress_pct": round(ts_binary_c.mean() * 100, 2),
                            "n_bars": n_causal, "cohens_kappa": kappa_c,
                            "agreement_pct": agree_c, "kappa_interp": kappa_label(kappa_c),
                        })
                        logger.info(f"    Timestamp validator — causal κ={kappa_c:.3f} ({kappa_label(kappa_c)})")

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

                if asset in causal_stress_by_asset:
                    c_stress = causal_stress_by_asset[asset]
                    n_align = min(len(c_stress), len(any_stress))
                    kappa_c, agree_c = cohens_kappa(c_stress[:n_align], any_stress[:n_align])
                    kappa_rows.append({
                        "fold": fold_n, "asset": asset, "crisis_event": crisis_label,
                        "hmm_type": "causal_filtered", "validator": "crossasset_simultaneous",
                        "hmm_stress_pct": round(c_stress.mean() * 100, 2),
                        "validator_stress_pct": round(any_stress.mean() * 100, 2),
                        "n_bars": n_align, "cohens_kappa": kappa_c,
                        "agreement_pct": agree_c, "kappa_interp": kappa_label(kappa_c),
                    })

            logger.info(f"\n    Cross-asset validator computed for {assets_present} (Fold {fold_n})")

    if not kappa_rows:
        logger.warning("  No kappa rows computed — check GCS connectivity")
        return None

    kappa_df = pl.DataFrame(kappa_rows).sort(["fold", "asset", "hmm_type", "validator"])
    kappa_df.write_csv(os.path.join(OUTPUT_DIR, "global_vs_causal_filtered_kappa.csv"))
    logger.info(f"\n  Tier 2 CSV saved: global_vs_causal_filtered_kappa.csv")

    logger.info("\n" + "=" * 72)
    logger.info("GLOBAL vs CAUSAL-FILTERED — KAPPA AGAINST EXTERNAL VALIDATORS")
    logger.info("=" * 72)
    logger.info(
        f"  {'F':<3} {'Asset':<10} {'Validator':<26} "
        f"{'Global κ':<10} {'Causal κ':<10} "
        f"{'Global interp':<18} {'Causal interp'}"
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
                c = fold_data.filter(
                    (pl.col("asset") == asset) & (pl.col("hmm_type") == "causal_filtered") &
                    (pl.col("validator") == validator))
                if g.is_empty() and c.is_empty():
                    continue
                g_k = f"{g['cohens_kappa'][0]:.3f}" if len(g) > 0 else "N/A"
                c_k = f"{c['cohens_kappa'][0]:.3f}" if len(c) > 0 else "no data"
                g_i = g["kappa_interp"][0] if len(g) > 0 else "N/A"
                c_i = c["kappa_interp"][0] if len(c) > 0 else "no data"
                logger.info(
                    f"  {fold_n:<3} {asset:<10} {validator:<26} "
                    f"{g_k:<10} {c_k:<10} {g_i:<18} {c_i}"
                )

    return kappa_df


def main():
    client = storage.Client()
    bucket = client.bucket(BUCKET)

    if not bucket.blob("v2/pipeline_markers/05c_causal_hmm_filter.done").exists():
        logger.error(
            "05c_causal_hmm_filter.py hasn't been run yet -- no causal-"
            "filtered labels to validate. Run that first."
        )
        return

    logger.info("=" * 60)
    logger.info("11c_causal_filtered_external_validation.py -- Tier 1 + Tier 2")
    logger.info("=" * 60)

    tier1_outputs = [
        os.path.join(OUTPUT_DIR, "crisis_validation_summary_causal.csv"),
        os.path.join(OUTPUT_DIR, "crisis_validation_stats_causal.csv"),
        os.path.join(OUTPUT_DIR, "crisis_validation_crossasset_causal.csv"),
    ]
    if all(os.path.exists(p) for p in tier1_outputs):
        logger.info("Tier 1 outputs already exist locally -- skipping. "
                     "Delete the CSVs above (or any one of them) to force a rerun.")
    else:
        run_tier1_comparison(bucket)

    tier2_output = os.path.join(OUTPUT_DIR, "global_vs_causal_filtered_kappa.csv")
    if os.path.exists(tier2_output):
        logger.info("Tier 2 output already exists locally -- skipping. "
                     "Delete global_vs_causal_filtered_kappa.csv to force a rerun.")
    else:
        run_tier2_causal(bucket)

    logger.info("\n" + "=" * 60)
    logger.info("Tier 1 + Tier 2 complete. Tier 3 (silent event discovery) "
                 "not yet implemented in this file -- natural next addition "
                 "once this is verified.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()