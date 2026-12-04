"""Simple baselines the model has to beat.

All shifts are done by joining on (asset, time + lag), never by moving rows
up one position. In v1 the pooled table was sorted by time with three assets
interleaved, so "previous row" usually meant a different coin (bug B2).
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl


def lagged(df: pl.DataFrame, col: str, lag_minutes: float, out: str | None = None) -> pl.DataFrame:
    """Value of ``col`` for the SAME asset ``lag_minutes`` earlier (null if that bar is missing)."""
    out = out or f"{col}_lag{lag_minutes:g}m"
    past = df.select(
        "asset", (pl.col("time") + timedelta(minutes=lag_minutes)).alias("time"), pl.col(col).alias(out)
    )
    return df.join(past, on=["asset", "time"], how="left")


def persistence(df: pl.DataFrame, state_col: str, lag_minutes: float) -> pl.Series:
    """Predict that the state now equals the state ``lag_minutes`` ago, same asset."""
    return lagged(df, state_col, lag_minutes, "_p")["_p"]


def base_rate(train_y: np.ndarray, n: int) -> np.ndarray:
    return np.full(n, float(np.nanmean(train_y)))


def _fires(x: np.ndarray, cut: float, direction: str) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.nan)
    with np.errstate(invalid="ignore"):
        out = (x < cut) if direction == "below" else (x > cut)
    return np.where(np.isnan(x), False, out)


def threshold_rule(train: pl.DataFrame, test: pl.DataFrame, col: str, target: str = "target",
                   direction: str = "above", quantiles=None) -> tuple[np.ndarray, float]:
    """Warn when ``col`` is above (or below) a cut chosen on TRAINING data to maximise F1.

    Returns (0/1 predictions on test, chosen cut)."""
    from sklearn.metrics import f1_score

    if quantiles is None:
        quantiles = np.linspace(0.5, 0.995, 40) if direction == "above" else np.linspace(0.005, 0.5, 40)
    tr = train.drop_nulls([col, target])
    x, y = tr[col].to_numpy().astype(float), tr[target].to_numpy()
    best_cut, best_f1 = np.nan, -1.0
    for c in np.quantile(x, quantiles):
        f = f1_score(y, _fires(x, c, direction), zero_division=0)
        if f > best_f1:
            best_cut, best_f1 = c, f
    pred = _fires(test[col].cast(pl.Float64).to_numpy(), best_cut, direction).astype(float)
    return pred, float(best_cut)


def combined_rule(train: pl.DataFrame, test: pl.DataFrame, rules, target: str = "target",
                  grid: int = 15) -> tuple[np.ndarray, list[float]]:
    """Warn only when ALL rules fire, e.g. [["RV_300s","above"], ["book_depth_10bps_min","below"]].
    Cuts are searched jointly on a grid of training quantiles (max F1)."""
    import itertools
    from sklearn.metrics import f1_score

    cols = [c for c, _ in rules]
    tr = train.drop_nulls(cols + [target])
    y = tr[target].to_numpy()
    grids = []
    for c, d in rules:
        qs = np.linspace(0.5, 0.99, grid) if d == "above" else np.linspace(0.01, 0.5, grid)
        grids.append(np.quantile(tr[c].to_numpy().astype(float), qs))
    best, best_f1 = None, -1.0
    for cuts in itertools.product(*grids):
        fire = np.ones(tr.height, bool)
        for (c, d), cut in zip(rules, cuts):
            fire &= _fires(tr[c].to_numpy().astype(float), cut, d)
        f = f1_score(y, fire, zero_division=0)
        if f > best_f1:
            best, best_f1 = cuts, f
    fire = np.ones(test.height, bool)
    for (c, d), cut in zip(rules, best):
        fire &= _fires(test[c].cast(pl.Float64).to_numpy(), cut, d)
    return fire.astype(float), [float(c) for c in best]


# --------------------------------------------------------------------------
# Score baselines (Step 6b). Each gives a SCORE per row (higher = warn more),
# so PR-AUC can be compared with the models; the warning cut is chosen on
# training rows only (max F1).
# --------------------------------------------------------------------------

def fit_cut(score: np.ndarray, y: np.ndarray, quantiles=None) -> float:
    """Cut on ``score`` that maximises F1 on training rows (warn when score >= cut)."""
    s, y = np.asarray(score, float), np.asarray(y, float)
    ok = np.isfinite(s) & np.isfinite(y)
    s, y = s[ok], y[ok].astype(int)
    if len(s) == 0 or y.sum() == 0:
        return float("inf")
    if quantiles is None:
        quantiles = np.concatenate([np.linspace(0.5, 0.99, 50), np.linspace(0.991, 0.9995, 10)])
    cuts = np.unique(np.quantile(s, quantiles))
    order = np.argsort(s, kind="stable")
    s_sorted, pos_sorted = s[order], y[order]
    pos_above = np.concatenate([np.cumsum(pos_sorted[::-1])[::-1], [0]])   # positives at index >= i
    first = np.searchsorted(s_sorted, cuts, side="left")                  # rows with s >= cut
    tp = pos_above[first]
    flagged = len(s) - first
    f1 = 2 * tp / np.maximum(flagged + y.sum(), 1)
    return float(cuts[int(np.argmax(f1))])


def rule_score(df: pl.DataFrame, col: str, direction: str) -> np.ndarray:
    """The column itself, signed so that higher = more alarming. NaN stays NaN."""
    x = df[col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    return x if direction == "above" else -x


def _pct(train_x: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Percentile of x within the training distribution (0..1); NaN stays NaN."""
    ref = np.sort(train_x[np.isfinite(train_x)])
    out = np.searchsorted(ref, x, side="right") / max(len(ref), 1)
    return np.where(np.isfinite(x), out, np.nan)


def combined_score(train: pl.DataFrame, test: pl.DataFrame, rules) -> tuple[np.ndarray, np.ndarray]:
    """"All rules fire": the score is the LOWEST training-percentile of the signed
    rule scores, so it is high only when every rule is high."""
    tr_p, te_p = [], []
    for col, d in rules:
        a, b = rule_score(train, col, d), rule_score(test, col, d)
        tr_p.append(_pct(a, a))
        te_p.append(_pct(a, b))
    return np.min(np.vstack(tr_p), 0), np.min(np.vstack(te_p), 0)


def clock_score(train: pl.DataFrame, test: pl.DataFrame, target: str = "target",
                bin_minutes: int = 5, prior: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    """How often a stress onset followed this New York clock time in TRAINING
    data: rate per (5-minute bin of the day, day type Mon-Thu / Fri / Sat / Sun),
    shrunk towards the overall rate (``prior`` pseudo-rows)."""
    from maic.calendar import ny_clock

    def cells(df):
        m, wd = ny_clock(df["time"])
        day = np.minimum(np.maximum(wd - 3, 0), 3)      # Mon-Thu 0, Fri 1, Sat 2, Sun 3
        return (m // bin_minutes) * 4 + day

    y = train[target].cast(pl.Float64).to_numpy()
    c_tr = cells(train)
    ok = np.isfinite(y)
    n_cells = (1440 // bin_minutes) * 4
    pos = np.bincount(c_tr[ok], weights=y[ok], minlength=n_cells)
    cnt = np.bincount(c_tr[ok], minlength=n_cells)
    base = y[ok].mean() if ok.any() else 0.0
    rate = (pos + prior * base) / (cnt + prior)
    return rate[c_tr], rate[cells(test)]


def recent_events_score(df: pl.DataFrame, events: pl.DataFrame, window_minutes: float,
                        confirm_minutes: float, scope: str = "same") -> np.ndarray:
    """Number of stress events CONFIRMED in (t - window, t]: on the same series
    (``scope="same"``) or on any other series (``"other"``). An event is only
    known ``confirm_minutes`` after it starts (the minimum duration)."""
    if events is None or events.height == 0:
        return np.zeros(df.height)
    conf = events.with_columns((pl.col("start") + timedelta(minutes=confirm_minutes)).alias("c"))
    all_c = np.sort(conf["c"].dt.replace_time_zone(None).to_numpy())
    w = np.timedelta64(int(window_minutes * 60), "s")
    out = np.zeros(df.height)
    idx = np.arange(df.height)
    for asset in df["asset"].unique().to_list():
        rows = idx[(df["asset"] == asset).to_numpy()]
        t = df["time"].dt.replace_time_zone(None).to_numpy()[rows]
        own = np.sort(conf.filter(pl.col("asset") == asset)["c"].dt.replace_time_zone(None).to_numpy())
        n_own = np.searchsorted(own, t, "right") - np.searchsorted(own, t - w, "right")
        if scope == "same":
            out[rows] = n_own
        else:
            n_all = np.searchsorted(all_c, t, "right") - np.searchsorted(all_c, t - w, "right")
            out[rows] = n_all - n_own
    return out


def hmm_score(train: pl.DataFrame, test: pl.DataFrame, features=None, recent_days: float = 60,
              n_seeds: int = 3, n_iter: int = 50, cut_days: float = 15) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """v1's HMM done causally: per series, fit on the last ``recent_days`` of training
    data EXCEPT the final ``cut_days``, then forward-filter (no look-ahead).
    Score = P(stress state). The warning cut is chosen on those final ``cut_days``,
    which the HMM did not see (out-of-sample, like the models' validation month), so
    the cut is not set on over-confident in-sample probabilities.
    Returns (rows used for the cut, their scores, test scores)."""
    from maic.labels.hmm import HMM_FEATURES_V1, decode, fit_hmm

    features = list(features or HMM_FEATURES_V1)
    tr_parts, s_tr, s_te = [], [], np.full(test.height, np.nan)
    te_idx = np.arange(test.height)
    for asset in test["asset"].unique(maintain_order=True).to_list():
        a_tr = train.filter(pl.col("asset") == asset).sort("time")
        if a_tr.height == 0:
            continue
        t_end = a_tr["time"].max()
        a_tr = a_tr.filter(pl.col("time") >= t_end - timedelta(days=recent_days))
        # short histories (tests, first fold): hold out at most a quarter of the window
        hold = min(timedelta(days=cut_days), (t_end - a_tr["time"].min()) / 4)
        fit_part = a_tr.filter(pl.col("time") < t_end - hold)
        cut_part = a_tr.filter(pl.col("time") >= t_end - hold)
        finite = fit_part.select(pl.all_horizontal([pl.col(c).cast(pl.Float64).is_finite() for c in features]))
        if int(finite.to_series().fill_null(False).sum()) < 1000 or cut_part.height == 0:
            continue
        fitted = fit_hmm(fit_part, features, n_seeds=n_seeds, n_iter=n_iter)
        tr_parts.append(cut_part)
        s_tr.append(decode(fitted, cut_part, "filter")["p_stress"].fill_null(np.nan).to_numpy())
        mask = (test["asset"] == asset).to_numpy()
        a_te = test.filter(pl.col("asset") == asset)
        order = np.argsort(a_te["time"].to_numpy(), kind="stable")
        dec = decode(fitted, a_te[order], "filter")["p_stress"].fill_null(np.nan).to_numpy()
        back = np.empty_like(dec)
        back[order] = dec
        s_te[te_idx[mask]] = back
    tr = pl.concat(tr_parts) if tr_parts else train.head(0)
    return tr, (np.concatenate(s_tr) if s_tr else np.zeros(0)), s_te
