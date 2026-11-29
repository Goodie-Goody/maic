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
