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


def threshold_rule(train: pl.DataFrame, test: pl.DataFrame, col: str, target: str = "target",
                   quantiles=np.linspace(0.5, 0.995, 40)) -> tuple[np.ndarray, float]:
    """Score = 1 if ``col`` is above a cut chosen on TRAINING data to maximise F1.

    Returns (0/1 predictions on test, chosen cut)."""
    from sklearn.metrics import f1_score

    tr = train.drop_nulls([col, target])
    x, y = tr[col].to_numpy(), tr[target].to_numpy()
    best_cut, best_f1 = np.inf, -1.0
    for c in np.quantile(x, quantiles):
        f = f1_score(y, x > c, zero_division=0)
        if f > best_f1:
            best_cut, best_f1 = c, f
    pred = (test[col].fill_null(-np.inf).to_numpy() > best_cut).astype(float)
    return pred, float(best_cut)
