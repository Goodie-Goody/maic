"""
05d_walkforward_causal_filter.py

The fully-causal combination: walk-forward HMM refitting (fit only on data
strictly before each fold's test window, from 11a_local_global_hmm.py) +
causal forward-filter decoding (never looks ahead, not even within the
test window, from 05c_causal_hmm_filter.py).

WHY THIS SCRIPT EXISTS

05c isolated one variable: same globally-fit (leaky) HMM as the paper's
Viterbi labels, only the decoding method changed. That showed forward
filtering barely moves the labels (97-98% agreement, near-identical
Tier 1/Tier 2 validation results) -- but that result mostly reflects that
both methods share the same leaky fit, not that leakage is resolved.

11a's local HMM removes leakage from the FITTING step (walk-forward,
strictly prior data only) but still decodes with Viterbi over the entire
test window at once -- meaning bar 1 of a fold's test window can still be
labeled using knowledge of bar 10,000 of that SAME test window. Real
leakage, just narrower in scope than the global model's.

This script removes both: the HMM is refit per fold on strictly prior
data (same as 11a), AND decoded with the causal forward filter (same as
05c) -- so no bar's label ever depends on any observation after it, not
from outside the fold, not from later in the same test window either.
This is the actual fully-causal test for temporal leakage as described in
the leakage-safety framework's Protocol A + Protocol C combined.

WHAT THIS DOES NOT CLAIM TO FIX

Design choices made with full-dataset hindsight -- 3 states, EM settings,
labeling states calm/elevated/stress by RV rank -- are a different,
diffuse kind of look-ahead this script doesn't and can't address. This is
the fully-causal answer to TEMPORAL leakage specifically, not an
unconditional zero-leakage claim.

OUTPUT

v2/labels_walkforward_causal/fold_{n}/{asset}-labels-{year}-{month}.parquet
    Same schema as 05c's output (time, label, prob_calm, prob_elevated,
    prob_stress). Organized by fold, like 11a's local labels, since the
    model itself differs per fold (unlike 05c/05a, which fit once globally).

Prints a first-look comparison against BOTH the global Viterbi labels and
05c's causal-filtered labels for each fold's test window, on the same
crisis-window stress-rate basis used throughout this project.

This does not run the full three-tier external validation (that would be
the natural next script, mirroring 11c, once this first look is verified).

Usage:
    python3 scripts/05d_walkforward_causal_filter.py
"""

import sys
import os
import gc
import io
import pickle
import time
import logging
import importlib.util
import tempfile

import numpy as np
import polars as pl
from google.cloud import storage

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

from config import ASSETS, BUCKET, WINDOWS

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


local_mod  = load_sibling("11a_local_global_hmm.py", "local_hmm_module")
causal_mod = load_sibling("05c_causal_hmm_filter.py", "causal_filter_module")

FOLD_TRAIN_WINDOWS = local_mod.FOLD_TRAIN_WINDOWS
FOLD_TEST_WINDOWS  = local_mod.FOLD_TEST_WINDOWS
FOLD_CRISIS_LABEL  = local_mod.FOLD_CRISIS_LABEL
HMM_FEATURES       = local_mod.HMM_FEATURES
clean_features         = local_mod.clean_features
load_features_for_windows = local_mod.load_features_for_windows
fit_local_hmm           = local_mod.fit_local_hmm
causal_forward_filter   = causal_mod.causal_forward_filter

OUTPUT_PREFIX = "v2/labels_walkforward_causal/"
GLOBAL_LABELS_PREFIX = "v2/labels/"
CAUSAL_LABELS_PREFIX = "v2/labels_causal_filtered/"
STATE_NAMES = {0: "calm", 1: "elevated", 2: "stress"}


def fold_already_done(bucket, fold_n, asset, test_window):
    """Same idempotency approach as 05c: only skip if every expected
    month's output already exists, not just some of them."""
    prefix = f"{OUTPUT_PREFIX}fold_{fold_n}/"
    start_ym, end_ym = test_window
    sy, sm = int(start_ym[:4]), int(start_ym[5:])
    ey, em = int(end_ym[:4]), int(end_ym[5:])
    y, m = sy, sm
    while (y, m) <= (ey, em):
        if not bucket.blob(f"{prefix}{asset}-labels-{y}-{m:02d}.parquet").exists():
            return False
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return True


def stress_rate(labels_np):
    if labels_np is None or len(labels_np) == 0:
        return None
    return round((labels_np == 2).mean() * 100, 1)


def load_comparison_labels(bucket, prefix, asset, test_window):
    """Load global or 05c-causal labels for the same test window, for the
    first-look comparison printout."""
    start_ym, end_ym = test_window
    sy, sm = int(start_ym[:4]), int(start_ym[5:])
    ey, em = int(end_ym[:4]), int(end_ym[5:])
    frames = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        blob_path = f"{prefix}{asset}-labels-{y}-{m:02d}.parquet"
        blob = bucket.blob(blob_path)
        if blob.exists():
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
            try:
                blob.download_to_filename(tmp.name)
                frames.append(pl.read_parquet(tmp.name, columns=["time", "label"]))
            finally:
                os.remove(tmp.name)
        m += 1
        if m > 12:
            m, y = 1, y + 1
    if not frames:
        return None
    return pl.concat(frames).sort("time")


def process_fold_asset(bucket, fold_n, asset, train_windows, test_window):
    if fold_already_done(bucket, fold_n, asset, test_window):
        logger.info(f"  [{asset}] Fold {fold_n} already processed -- skipping")
        return None

    overall_start = time.time()
    logger.info(f"  [{asset}] Fold {fold_n}: fitting walk-forward HMM on {train_windows}")

    train_df = load_features_for_windows(bucket, asset, train_windows)
    if train_df is None or train_df.is_empty():
        logger.warning(f"  [{asset}] No training features for Fold {fold_n} -- skipping")
        return

    train_clean = train_df.drop_nulls(subset=HMM_FEATURES)
    if len(train_clean) < 500:
        logger.warning(
            f"  [{asset}] Fold {fold_n}: only {len(train_clean)} training bars -- "
            f"HMM may be unreliable, proceeding anyway (this itself is informative)"
        )

    train_np = train_clean[HMM_FEATURES].to_numpy().astype(np.float64)
    fit_start = time.time()
    model, scaler, ll = fit_local_hmm(train_np)
    fit_elapsed = time.time() - fit_start
    logger.info(f"    Fit took {fit_elapsed:.1f}s ({len(train_np):,} training bars, 5 seeds)")

    if model is None:
        logger.warning(f"  [{asset}] Fold {fold_n}: all seeds failed to fit -- skipping")
        return

    test_df = load_features_for_windows(bucket, asset, [test_window])
    if test_df is None or test_df.is_empty():
        logger.warning(f"  [{asset}] No test features for Fold {fold_n} -- skipping")
        return

    test_clean = test_df.drop_nulls(subset=HMM_FEATURES)
    test_np = clean_features(test_clean[HMM_FEATURES].to_numpy().astype(np.float64))
    X_scaled = scaler.transform(test_np)
    if not np.isfinite(X_scaled).all():
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    logger.info(f"  [{asset}] Fold {fold_n}: causal-filtering {len(X_scaled):,} test bars")
    decode_start = time.time()
    filtered = causal_forward_filter(model, X_scaled)
    decode_elapsed = time.time() - decode_start
    logger.info(f"    Decode took {decode_elapsed:.1f}s ({len(X_scaled):,} test bars)")

    # Remap raw HMM component indices to ordered 0/1/2 = calm/elevated/
    # stress by RV mean rank -- same convention as 05a/05c/11a.
    rv_idx = HMM_FEATURES.index("RV_300s")
    order = np.argsort([model.means_[i][rv_idx] for i in range(model.n_components)])
    remapped = np.zeros_like(filtered)
    for ordered_idx, raw_idx in enumerate(order):
        remapped[:, ordered_idx] = filtered[:, raw_idx]

    labels = remapped.argmax(axis=1)

    for label, name in STATE_NAMES.items():
        pct = (labels == label).mean() * 100
        logger.info(f"    State {label} ({name}): {pct:.1f}%")

    result_df = test_clean.select(["time"]).with_columns([
        pl.Series("label", labels),
        pl.Series("prob_calm", remapped[:, 0]),
        pl.Series("prob_elevated", remapped[:, 1]),
        pl.Series("prob_stress", remapped[:, 2]),
    ])

    # First-look comparison against global and 05c causal-filtered, same window
    global_df = load_comparison_labels(bucket, GLOBAL_LABELS_PREFIX, asset, test_window)
    causal05c_df = load_comparison_labels(bucket, CAUSAL_LABELS_PREFIX, asset, test_window)

    wf_rate = stress_rate(labels)
    g_rate = stress_rate(global_df["label"].to_numpy()) if global_df is not None else None
    c_rate = stress_rate(causal05c_df["label"].to_numpy()) if causal05c_df is not None else None
    crisis = FOLD_CRISIS_LABEL[fold_n]

    logger.info(
        f"    [{crisis}] stress rate -- walkforward_causal={wf_rate}%  "
        f"global={g_rate}%  05c_causal_filtered={c_rate}%"
    )

    # Save, partitioned by month within this fold's prefix
    result_df = result_df.with_columns([
        pl.col("time").dt.year().alias("_y"),
        pl.col("time").dt.month().alias("_m"),
    ])
    prefix = f"{OUTPUT_PREFIX}fold_{fold_n}/"
    for (yr, mo), grp in result_df.group_by(["_y", "_m"]):
        grp_clean = grp.drop(["_y", "_m"]).sort("time")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
        try:
            grp_clean.write_parquet(tmp.name, compression="snappy")
            bucket.blob(f"{prefix}{asset}-labels-{yr}-{mo:02d}.parquet").upload_from_filename(tmp.name)
        finally:
            os.remove(tmp.name)
            gc.collect()

    overall_elapsed = time.time() - overall_start
    logger.info(f"  [{asset}] Fold {fold_n}: saved to gs://{BUCKET}/{prefix} "
                f"(total {overall_elapsed:.1f}s including data load)")
    return overall_elapsed


def main():
    client = storage.Client()
    bucket = client.bucket(BUCKET)

    marker = "v2/pipeline_markers/05d_walkforward_causal_filter.done"
    if bucket.blob(marker).exists():
        logger.info("05d_walkforward_causal_filter -- already complete, skipping")
        logger.info(f"  To rerun: gsutil rm gs://{BUCKET}/{marker}")
        return

    logger.info("=" * 60)
    logger.info("05d_walkforward_causal_filter.py")
    logger.info("Walk-forward refit (11a) + causal forward-filter decode (05c)")
    logger.info("The fully-causal combination for temporal leakage")
    logger.info("=" * 60)

    run_start = time.time()
    total_elapsed = 0.0
    n_processed = 0

    for fold_n, train_windows in FOLD_TRAIN_WINDOWS.items():
        test_window = FOLD_TEST_WINDOWS[fold_n]
        logger.info(f"\nFold {fold_n} | test={test_window} | [{FOLD_CRISIS_LABEL[fold_n]}]")
        for asset in ASSETS:
            elapsed = process_fold_asset(bucket, fold_n, asset, train_windows, test_window)
            if elapsed is not None:
                total_elapsed += elapsed
                n_processed += 1
                logger.info(f"  Running total so far: {total_elapsed/60:.1f} min "
                            f"across {n_processed} fold-asset combinations processed")

    wall_clock_elapsed = time.time() - run_start
    logger.info(f"\nTotal wall-clock time this run: {wall_clock_elapsed/60:.1f} min")
    if n_processed > 0:
        logger.info(f"Average per fold-asset combination: {total_elapsed/n_processed:.1f}s")

    bucket.blob(marker).upload_from_string(b"")
    logger.info(f"\nDone marker written: gs://{BUCKET}/{marker}")
    logger.info("=" * 60)
    logger.info("05d_walkforward_causal_filter complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()