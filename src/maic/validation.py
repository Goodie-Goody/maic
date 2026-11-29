"""External validators for a set of stress labels.

Rules (each one fixes a v1 bug):
  * Look-back windows are in hours of clock time, not rows (B1).
  * The cross-asset reference for asset A uses ONLY the other assets, and is
    built from the same label variant being judged (B5).
  * Two series are compared only after an inner join on (asset, time) (B6).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def drawdown_flag(df: pl.DataFrame, lookback_hours: float, drawdown: float,
                  price_col: str = "close", out: str = "drawdown_flag") -> pl.DataFrame:
    """Flag bars whose price is at least ``drawdown`` (e.g. 0.05) below the
    rolling peak of the previous ``lookback_hours`` (same asset)."""
    window = f"{int(lookback_hours * 3600)}s"
    d = df.sort("asset", "time").with_columns(
        pl.col(price_col).rolling_max_by("time", window_size=window).over("asset").alias("_peak")
    )
    return d.with_columns(((pl.col(price_col) / pl.col("_peak") - 1) <= -drawdown).alias(out)).drop("_peak")


def cross_asset_reference(df: pl.DataFrame, flag_col: str, out: str = "others_flag") -> pl.DataFrame:
    """For each (asset, time): is ANY OTHER asset flagged at that time?
    Null when no other asset has data at that time."""
    per_time = df.group_by("time").agg(
        pl.col(flag_col).cast(pl.Int32).sum().alias("_n_flag"), pl.len().alias("_n")
    )
    d = df.join(per_time, on="time", how="left")
    others_flag = pl.col("_n_flag") - pl.col(flag_col).cast(pl.Int32)
    return d.with_columns(
        pl.when(pl.col("_n") > 1).then(others_flag > 0).otherwise(None).alias(out)
    ).drop("_n_flag", "_n")


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return float("nan")
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def kappa_joined(left: pl.DataFrame, right: pl.DataFrame, col_left: str, col_right: str,
                 min_overlap: float = 0.0) -> dict:
    """Cohen's kappa after an inner join on (asset, time). Reports how many rows matched."""
    j = left.select("asset", "time", pl.col(col_left).alias("_a")).join(
        right.select("asset", "time", pl.col(col_right).alias("_b")), on=["asset", "time"], how="inner"
    ).drop_nulls()
    overlap = j.height / max(min(left.height, right.height), 1)
    if overlap < min_overlap:
        raise ValueError(f"only {overlap:.1%} of rows matched on (asset, time)")
    return {"kappa": cohens_kappa(j["_a"].to_numpy(), j["_b"].to_numpy()),
            "n": j.height, "overlap": overlap}
