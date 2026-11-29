"""Moving-block bootstrap over TIME.

Neighbouring rows are nearly identical, so resampling single rows makes
uncertainty look tiny (v1's seed range of 0.0006 was not uncertainty). We
resample whole blocks of time -- all assets in a block move together, so
cross-asset dependence is kept too.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import polars as pl


def block_ids(times: pl.Series, block_minutes: float) -> np.ndarray:
    t = times.cast(pl.Datetime("us")).cast(pl.Int64).to_numpy() // 1_000_000
    return (t // int(block_minutes * 60)).astype(np.int64)


def block_bootstrap(df: pl.DataFrame, metric: Callable[[pl.DataFrame], float],
                    block_minutes: float = 24 * 60, n_boot: int = 500, seed: int = 0,
                    alpha: float = 0.05) -> dict:
    blocks = block_ids(df["time"], block_minutes)
    uniq, inverse = np.unique(blocks, return_inverse=True)
    rows_by_block = [np.flatnonzero(inverse == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_by_block[k] for k in pick])
        stats.append(metric(df[idx]))
    stats = np.asarray(stats, dtype=float)
    stats = stats[np.isfinite(stats)]
    return {"estimate": float(metric(df)),
            "ci_low": float(np.quantile(stats, alpha / 2)) if len(stats) else float("nan"),
            "ci_high": float(np.quantile(stats, 1 - alpha / 2)) if len(stats) else float("nan"),
            "n_blocks": int(len(uniq)), "n_boot_ok": int(len(stats))}
