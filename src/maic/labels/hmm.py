"""HMM regime labels -- kept from v1, now as a BASELINE, not as the target.

Two ways to turn a fitted HMM into labels:

    viterbi  reads the whole sequence, then picks the best path.
             Uses future data -> look-ahead. Only for reproducing v1.
    filter   forward filter: the state at t uses observations up to t only.
             Causal -> safe for a real-time system.

``walk_forward_filter`` refits the HMM on training data only for each fold
and filter-decodes the test window: the fully causal version.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.special import logsumexp

HMM_FEATURES_V1 = ["RV_300s", "OFI_300s", "Kyle_lambda_300s", "intensity_300s"]


@dataclass
class FittedHMM:
    model: object
    mean: np.ndarray
    std: np.ndarray
    state_map: dict[int, int]   # raw HMM state -> 0 calm / 1 elevated / 2 stress
    features: list[str]
    lo: np.ndarray | None = None    # training 0.1% / 99.9% values (after asinh): inputs are clipped to these
    hi: np.ndarray | None = None
    s0: np.ndarray | None = None    # typical size of each input: asinh(x / s0) tames heavy tails

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.s0 is not None:
            X = np.arcsinh(X / self.s0)
        if self.lo is not None:
            X = np.clip(X, self.lo, self.hi)
        return X

    def scale(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num((self.transform(X) - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0)


def fit_hmm(df: pl.DataFrame, features=HMM_FEATURES_V1, n_states: int = 3,
            n_seeds: int = 5, n_iter: int = 100, rank_feature: str = "RV_300s",
            robust: bool = True) -> FittedHMM:
    """Fit a diagonal Gaussian HMM, keep the best log-likelihood over seeds.
    States are named by the mean of ``rank_feature`` (lowest = calm)."""
    from hmmlearn.hmm import GaussianHMM

    X = df.select(features).drop_nulls().to_numpy().astype(float)
    X = X[np.isfinite(X).all(1)]                       # NaN / inf are missing too
    # Heavy tails (e.g. Kyle lambda up to 1e300) break the Gaussian fit: use
    # asinh(x / typical size), which is ~linear near 0 and ~log in the tails.
    # robust=False reproduces v1 exactly (plain z-scores).
    s0 = lo = hi = None
    if robust:
        s0 = np.median(np.abs(X), axis=0)
        s0[~np.isfinite(s0) | (s0 == 0)] = 1.0
        X = np.arcsinh(X / s0)
        lo, hi = np.quantile(X, 0.001, axis=0), np.quantile(X, 0.999, axis=0)
        X = np.clip(X, lo, hi)
    mean, std = X.mean(0), X.std(0)
    std[~np.isfinite(std) | (std == 0)] = 1.0
    Xs = (X - mean) / std
    best, best_ll = None, -np.inf
    for seed in range(n_seeds):
        m = GaussianHMM(n_components=n_states, covariance_type="diag",
                        n_iter=n_iter, random_state=seed)
        m.fit(Xs)
        ll = m.score(Xs)
        if ll > best_ll:
            best, best_ll = m, ll
    order = np.argsort(best.means_[:, features.index(rank_feature)])
    state_map = {int(raw): rank for rank, raw in enumerate(order)}
    return FittedHMM(best, mean, std, state_map, list(features), lo, hi, s0)


def forward_filter_proba(fitted: FittedHMM, X: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t) for every t. Causal by construction."""
    m = fitted.model
    log_b = m._compute_log_likelihood(fitted.scale(X))  # (T, K)
    log_A = np.log(m.transmat_ + 1e-300)
    T, K = log_b.shape
    out = np.empty((T, K))
    log_alpha = np.log(m.startprob_ + 1e-300) + log_b[0]
    log_alpha -= logsumexp(log_alpha)
    out[0] = log_alpha
    for t in range(1, T):
        log_alpha = logsumexp(log_alpha[:, None] + log_A, axis=0) + log_b[t]
        log_alpha -= logsumexp(log_alpha)
        out[t] = log_alpha
    return np.exp(out)


def decode(fitted: FittedHMM, df: pl.DataFrame, method: str = "filter") -> pl.DataFrame:
    """Return df[time, asset] + ``regime`` (0/1/2) and ``p_stress``. Rows with
    missing features get null labels. Decoding runs per asset."""
    parts = []
    for part in df.partition_by("asset", maintain_order=True):
        part = part.sort("time")
        ok = part.select(pl.all_horizontal(
            [pl.col(c).is_not_null() & pl.col(c).cast(pl.Float64).is_finite() for c in fitted.features]
        )).to_series().fill_null(False)
        sub = part.filter(ok)
        X = sub.select(fitted.features).to_numpy()
        if method == "viterbi":
            raw = fitted.model.predict(fitted.scale(X))
            proba = fitted.model.predict_proba(fitted.scale(X))
        elif method == "filter":
            proba = forward_filter_proba(fitted, X)
            raw = proba.argmax(1)
        else:
            raise ValueError("method must be 'viterbi' or 'filter'")
        regime = np.vectorize(fitted.state_map.get)(raw)
        stress_raw = [k for k, v in fitted.state_map.items() if v == 2][0]
        lab = sub.select("time", "asset").with_columns(
            pl.Series("regime", regime.astype(np.int8)),
            pl.Series("p_stress", proba[:, stress_raw]),
        )
        parts.append(part.select("time", "asset").join(lab, on=["time", "asset"], how="left"))
    return pl.concat(parts)


def walk_forward_filter(df: pl.DataFrame, folds, features=HMM_FEATURES_V1,
                        **fit_kwargs) -> pl.DataFrame:
    """Fully causal labels: for each fold, fit per asset on rows before the
    test start, filter-decode the test window."""
    out = []
    for i, (train_start, _train_end, test_start, test_end) in enumerate(folds, start=1):
        for asset_df in df.partition_by("asset", maintain_order=True):
            t = pl.col("time")
            train = asset_df.filter((t >= pl.lit(train_start).str.to_datetime(time_zone="UTC"))
                                    & (t < pl.lit(test_start).str.to_datetime(time_zone="UTC")))
            test = asset_df.filter((t >= pl.lit(test_start).str.to_datetime(time_zone="UTC"))
                                   & (t < pl.lit(test_end).str.to_datetime(time_zone="UTC")))
            if train.height < 100 or test.is_empty():
                continue
            fitted = fit_hmm(train, features, **fit_kwargs)
            out.append(decode(fitted, test, "filter").with_columns(pl.lit(i).alias("fold")))
    return pl.concat(out) if out else pl.DataFrame()
