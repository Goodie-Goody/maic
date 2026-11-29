"""
05c_causal_hmm_filter.py

Causal forward-filter decoding of the HMM as an alternative to the global
Viterbi labels produced by 05a_label_generation.py.

WHY THIS SCRIPT EXISTS

The paper defends global Viterbi decoding empirically: locally-fitted HMMs
(essentially Protocol A -- walk-forward refitting + local decoding) were
tested and produce miscalibrated stress rates (6.0% to 94.3% for identical
periods, see 11a_local_global_hmm.py). That result is real evidence against
that specific causal alternative -- but it isn't evidence against every
causal alternative.

Protocol C (forward filtering) is structurally different from Protocol A in
exactly the way that might matter here. Local Viterbi failed because
decoding a full discrete PATH from a short window is inherently unstable --
with too little data there's no clean global path to find. The forward
algorithm never attempts that. It only asks "what's my belief about the
CURRENT state given everything up to now," updated one step at a time. It
may be far more stable in short/online settings for exactly the reason
Viterbi-on-a-window is fragile.

WHAT THIS SCRIPT DOES DIFFERENTLY FROM 05a

Deliberately isolates ONE variable: the decoding method. It loads the SAME
already-fitted HMM (logs/{asset}_hmm_model.pkl, produced by 05a) and the
SAME fitted scaler -- no refitting -- then decodes with a causal forward
pass instead of global Viterbi. If 05a hasn't been run for an asset, this
script will fail loudly rather than silently fitting a different model.

Emission log-likelihoods are computed via the fitted GaussianHMM's own
_compute_log_likelihood() rather than a hand-rolled Gaussian log-pdf --
this guarantees exact numerical parity with hmmlearn's own internal
Viterbi/forward-backward computations (variance flooring etc.), which a
hand-rolled implementation could subtly diverge from. This is a private
hmmlearn method by naming convention; if a future hmmlearn version removes
or renames it, this script will raise a clear error rather than silently
producing wrong numbers.

OUTPUT

v2/labels_causal_filtered/{asset}-labels-{year}-{month}.parquet
    Columns: time, label (argmax of filtered posterior, same 0/1/2 =
    calm/elevated/stress convention as 05a), prob_calm, prob_elevated,
    prob_stress (the continuous filtered posteriors -- Protocol C
    specifically recommends feeding these to downstream models directly
    rather than collapsing to a discrete label, since they carry
    calibrated uncertainty a hard label discards).

Does NOT overwrite or touch v2/labels/ (the existing Viterbi labels).

WHAT THIS SCRIPT DOES NOT DO

This produces an alternative label set and a first-look comparison against
the existing Viterbi labels (crisis-window stress rates, agreement rate).
It does not run the full three-tier external validation (11a/11b) against
external validators (price drawdowns, documented timestamps, cross-asset
contagion) or a cross-evaluation falsification test. If this first look
suggests the filtered labels are a genuine improvement, that fuller
validation is the natural next script -- not attempted here.

Usage:
    python3 scripts/05c_causal_hmm_filter.py
"""

import sys
import os
import gc
import pickle
import logging
import tempfile
from datetime import date

import numpy as np
import polars as pl
from scipy.special import logsumexp
from google.cloud import storage

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from config import ASSETS, BUCKET, WINDOWS

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.join(REPO_ROOT, "gcp-key.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURES_PREFIX = "v2/features/"
OUTPUT_PREFIX   = "v2/labels_causal_filtered/"
MARKER          = "v2/pipeline_markers/05c_causal_hmm_filter.done"

# Must match 05a exactly -- this is a single-variable experiment
HMM_FEATURES = ["RV_300s", "OFI_300s", "Kyle_lambda_300s", "intensity_300s"]
STATE_NAMES  = {0: "calm", 1: "elevated", 2: "stress"}

KNOWN_STRESS_PERIODS = [
    ("COVID crash",     "2020-03-12", "2020-03-13"),
    ("May 2021 crash",  "2021-05-19", "2021-05-20"),
    ("Terra-Luna",      "2022-05-09", "2022-05-12"),
    ("FTX collapse",    "2022-11-08", "2022-11-11"),
]


def load_features(gcs_client, bucket, asset):
    """Same loading logic as 05a: concatenate every window's features for
    this asset into one continuous, chronologically-sorted series."""
    frames = []
    for start_ym, end_ym in WINDOWS:
        sy, sm = int(start_ym[:4]), int(start_ym[5:])
        ey, em = int(end_ym[:4]), int(end_ym[5:])
        y, m = sy, sm
        while (y, m) <= (ey, em):
            blob_path = f"{FEATURES_PREFIX}{asset}-features-{y}-{m:02d}.parquet"
            blob = bucket.blob(blob_path)
            if blob.exists():
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
                try:
                    blob.download_to_filename(tmp.name)
                    df = pl.read_parquet(tmp.name)
                    frames.append(df.with_columns([
                        pl.lit(y).alias("year"),
                        pl.lit(m).alias("month"),
                    ]))
                finally:
                    os.remove(tmp.name)
            m += 1
            if m > 12:
                m, y = 1, y + 1

    if not frames:
        return None
    combined = pl.concat(frames).sort("time")
    logger.info(f"  Loaded {combined.shape[0]:,} observations for {asset}")
    return combined


def load_fitted_model(asset):
    """Load the SAME model 05a already fit -- no refitting. This is what
    makes the comparison a genuine single-variable experiment: identical
    transition/emission parameters, only the decoding method differs."""
    model_path = os.path.join(REPO_ROOT, "logs", f"{asset}_hmm_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found. Run scripts/05a_label_generation.py "
            f"for {asset} first -- this script decodes with the SAME "
            f"fitted model, it doesn't fit its own."
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


if _NUMBA_AVAILABLE:
    # cache=False: numba's disk cache breaks when this module is loaded
    # dynamically (e.g. by 05d_walkforward_causal_filter.py), causing a
    # ModuleNotFoundError on a later process. Recompiling each run is cheap.
    @njit(cache=False)
    def _forward_pass_jit(log_emission, log_transmat, log_startprob):
        """
        Same recursion as the pure-numpy version, compiled. The math is
        identical -- log_alpha[t,j] = log_emission[t,j] +
        logsumexp_i(log_alpha[t-1,i] + log_transmat[i,j]) -- this just
        eliminates per-step numpy dispatch overhead, which dominates when
        n_states is tiny (3) and n_samples is in the millions. logsumexp
        is hand-written here since numba doesn't support scipy's version.
        """
        n_samples, n_states = log_emission.shape
        log_alpha = np.zeros((n_samples, n_states))
        log_alpha[0] = log_startprob + log_emission[0]

        for t in range(1, n_samples):
            for j in range(n_states):
                # logsumexp over log_alpha[t-1, :] + log_transmat[:, j]
                m = -np.inf
                for i in range(n_states):
                    v = log_alpha[t - 1, i] + log_transmat[i, j]
                    if v > m:
                        m = v
                s = 0.0
                for i in range(n_states):
                    s += np.exp(log_alpha[t - 1, i] + log_transmat[i, j] - m)
                log_alpha[t, j] = log_emission[t, j] + m + np.log(s)

        return log_alpha


def causal_forward_filter(model, X_scaled):
    """
    Pure causal forward algorithm: P(S_t = j | O_1, ..., O_t) computed
    sequentially, using only observations up to and including t.

    This is NOT hmmlearn's built-in predict_proba() -- that computes
    forward-BACKWARD posteriors, i.e. smoothed estimates using the full
    sequence including future observations, which has exactly the same
    look-ahead problem as Viterbi, just expressed as probabilities instead
    of a discrete path. This function only ever uses the past.

    Uses a numba-compiled hot loop when available (10-30x faster on
    million-row sequences -- the recursion is inherently sequential, but
    per-step work is tiny, so numpy call overhead dominates without JIT).
    Falls back to pure numpy if numba isn't installed; same result either
    way, verified identical via the correctness checks in this script's
    accompanying tests.

    Log-space throughout for numerical stability over long sequences.
    Returns (n_samples, n_states) array of filtered posteriors (each row
    sums to 1).
    """
    try:
        log_emission = model._compute_log_likelihood(X_scaled)
    except AttributeError as e:
        raise RuntimeError(
            "model._compute_log_likelihood() not found -- hmmlearn's "
            "internal API may have changed. This script deliberately "
            "relies on it for exact numerical parity with the fitted "
            "model's own emission computation (variance flooring etc.); "
            "a hand-rolled Gaussian log-pdf could silently diverge from "
            "what the model actually learned. Check your hmmlearn version."
        ) from e

    n_samples, n_states = log_emission.shape
    log_transmat = np.log(np.clip(model.transmat_, 1e-300, None))
    log_startprob = np.log(np.clip(model.startprob_, 1e-300, None))

    if _NUMBA_AVAILABLE:
        log_alpha = _forward_pass_jit(
            log_emission.astype(np.float64),
            log_transmat.astype(np.float64),
            log_startprob.astype(np.float64),
        )
    else:
        log_alpha = np.zeros((n_samples, n_states))
        log_alpha[0] = log_startprob + log_emission[0]
        for t in range(1, n_samples):
            prev = log_alpha[t - 1][:, None] + log_transmat
            log_alpha[t] = log_emission[t] + logsumexp(prev, axis=0)

    # Normalize each row to a proper probability distribution (softmax)
    filtered = np.exp(log_alpha - logsumexp(log_alpha, axis=1, keepdims=True))
    return filtered


def compare_to_existing_labels(bucket, asset, filtered_df):
    """
    First-look comparison against the existing Viterbi labels: crisis-
    window stress rates (mirrors 05a's validate_against_events) plus an
    overall agreement rate. Not the full three-tier external validation --
    a quick, honest signal for whether pursuing that fuller validation is
    worthwhile.
    """
    viterbi_frames = []
    months = filtered_df.select(["year", "month"]).unique().sort(["year", "month"])
    for row in months.iter_rows(named=True):
        blob_path = f"v2/labels/{asset}-labels-{row['year']}-{row['month']:02d}.parquet"
        blob = bucket.blob(blob_path)
        if not blob.exists():
            continue
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
        try:
            blob.download_to_filename(tmp.name)
            viterbi_frames.append(pl.read_parquet(tmp.name).rename({"label": "viterbi_label"}))
        finally:
            os.remove(tmp.name)

    if not viterbi_frames:
        logger.warning(f"  No existing Viterbi labels found for {asset} -- skipping comparison")
        return

    viterbi_df = pl.concat(viterbi_frames)
    joined = filtered_df.join(viterbi_df, on="time", how="inner")

    agreement = (joined["label"] == joined["viterbi_label"]).mean() * 100
    logger.info(f"  Overall label agreement (filtered vs Viterbi): {agreement:.1f}%")

    logger.info(f"  Crisis-window stress rates -- causal-filtered vs Viterbi:")
    dated = joined.with_columns(pl.col("time").dt.date().alias("date"))
    for event_name, start_str, end_str in KNOWN_STRESS_PERIODS:
        start = date(int(start_str[:4]), int(start_str[5:7]), int(start_str[8:]))
        end   = date(int(end_str[:4]),   int(end_str[5:7]),   int(end_str[8:]))
        period = dated.filter((pl.col("date") >= start) & (pl.col("date") <= end))
        if period.is_empty():
            logger.info(f"    {event_name}: not in dataset windows")
            continue
        filt_stress = (period["label"] == 2).mean() * 100
        vit_stress  = (period["viterbi_label"] == 2).mean() * 100
        logger.info(
            f"    {event_name}: filtered={filt_stress:.1f}% stress, "
            f"viterbi={vit_stress:.1f}% stress"
        )


def asset_already_done(bucket, asset):
    """
    True only if EVERY expected month's output already exists for this
    asset -- not just some of them. A partial set (e.g. from a crash
    mid-upload) should not be treated as complete.
    """
    for start_ym, end_ym in WINDOWS:
        sy, sm = int(start_ym[:4]), int(start_ym[5:])
        ey, em = int(end_ym[:4]), int(end_ym[5:])
        y, m = sy, sm
        while (y, m) <= (ey, em):
            output_blob = f"{OUTPUT_PREFIX}{asset}-labels-{y}-{m:02d}.parquet"
            # Only require months that actually have source features --
            # some months may legitimately not exist (e.g. SOL pre-listing)
            if bucket.blob(f"{FEATURES_PREFIX}{asset}-features-{y}-{m:02d}.parquet").exists():
                if not bucket.blob(output_blob).exists():
                    return False
            m += 1
            if m > 12:
                m, y = 1, y + 1
    return True


def process_asset(gcs_client, bucket, asset):
    if asset_already_done(bucket, asset):
        logger.info(f"Skipping {asset} -- already fully processed "
                     f"(a crash or interruption on a later asset shouldn't "
                     f"force redoing this one)")
        return

    logger.info(f"Processing {asset}")

    df = load_features(gcs_client, bucket, asset)
    if df is None:
        logger.warning(f"  No features found for {asset}, skipping")
        return

    model_data = load_fitted_model(asset)
    model      = model_data["model"]
    scaler     = model_data["scaler"]
    state_map  = model_data["state_map"]

    if model_data["hmm_features"] != HMM_FEATURES:
        raise ValueError(
            f"Feature mismatch: fitted model used {model_data['hmm_features']}, "
            f"this script expects {HMM_FEATURES}. Not a valid single-variable "
            f"comparison if these differ."
        )

    X = df.select(HMM_FEATURES).to_numpy()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X_scaled = scaler.transform(X)  # SAME fitted scaler, never refit here

    logger.info(f"  Running causal forward filter over {len(X_scaled):,} observations")
    filtered_posteriors = causal_forward_filter(model, X_scaled)

    # Remap raw HMM component indices to the ordered 0/1/2 = calm/elevated/
    # stress convention, using the SAME state_map 05a already computed.
    n_states = filtered_posteriors.shape[1]
    remapped = np.zeros_like(filtered_posteriors)
    for raw_idx, ordered_idx in state_map.items():
        remapped[:, ordered_idx] = filtered_posteriors[:, raw_idx]

    filtered_labels = remapped.argmax(axis=1)

    for label, name in STATE_NAMES.items():
        count = (filtered_labels == label).sum()
        pct = count / len(filtered_labels) * 100
        logger.info(f"  State {label} ({name}): {count:,} observations ({pct:.1f}%)")

    result_df = df.with_columns([
        pl.Series("label", filtered_labels),
        pl.Series("prob_calm", remapped[:, 0]),
        pl.Series("prob_elevated", remapped[:, 1]),
        pl.Series("prob_stress", remapped[:, 2]),
    ])

    compare_to_existing_labels(bucket, asset, result_df)

    months = result_df.select(["year", "month"]).unique().sort(["year", "month"])
    for row in months.iter_rows(named=True):
        year, month = row["year"], row["month"]
        month_df = result_df.filter(
            (pl.col("year") == year) & (pl.col("month") == month)
        ).select(["time", "label", "prob_calm", "prob_elevated", "prob_stress"])

        output_blob = f"{OUTPUT_PREFIX}{asset}-labels-{year}-{month:02d}.parquet"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".parquet")
        try:
            month_df.write_parquet(tmp.name, compression="snappy")
            bucket.blob(output_blob).upload_from_filename(tmp.name)
        finally:
            os.remove(tmp.name)
            gc.collect()

    logger.info(f"  Saved causal-filtered labels for {asset} to gs://{BUCKET}/{OUTPUT_PREFIX}")


def main():
    client = storage.Client()
    bucket = client.bucket(BUCKET)

    if bucket.blob(MARKER).exists():
        logger.info("05c_causal_hmm_filter -- already complete, skipping")
        logger.info(f"  To rerun: gsutil rm gs://{BUCKET}/{MARKER}")
        return

    logger.info("=" * 60)
    logger.info("05c_causal_hmm_filter.py")
    logger.info("Protocol C: causal forward-filtered posteriors")
    logger.info("Same fitted HMM as 05a -- only the decoding method differs")
    logger.info("=" * 60)

    for asset in ASSETS:
        process_asset(client, bucket, asset)

    bucket.blob(MARKER).upload_from_string(b"")
    logger.info(f"Done marker written: gs://{BUCKET}/{MARKER}")
    logger.info("=" * 60)
    logger.info("05c_causal_hmm_filter complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()