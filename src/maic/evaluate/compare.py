"""Fast PR-AUC with a day-block bootstrap, and paired model-vs-baseline tests.

Bootstrapping 3 million rows hundreds of times with sklearn is too slow, so the
rows are sorted by score ONCE and each bootstrap sample is expressed as row
weights (how many times each row's day was drawn). Average precision is then
a few cumulative sums. Ties are handled like sklearn (one step per distinct
score), so with all weights = 1 the result equals sklearn's
``average_precision_score``.
"""

from __future__ import annotations

import numpy as np
import polars as pl


class SortedScore:
    """One score column, sorted once (highest first), ready for weighted AP."""

    def __init__(self, score: np.ndarray, y: np.ndarray):
        ok = np.isfinite(score) & np.isfinite(y)
        self.rows = np.flatnonzero(ok)
        order = np.argsort(-score[ok], kind="stable")
        self.rows = self.rows[order]
        s = score[ok][order]
        self.y = y[ok][order].astype(float)
        last = np.ones(len(s), bool)
        last[:-1] = s[1:] != s[:-1]
        self.group_end = np.flatnonzero(last)        # last row of each run of equal scores

    def ap(self, w_all: np.ndarray | None = None) -> float:
        w = np.ones(len(self.y)) if w_all is None else w_all[self.rows]
        wy = w * self.y
        pos = wy.sum()
        if pos <= 0:
            return float("nan")
        tp = np.cumsum(wy)[self.group_end]
        n = np.cumsum(w)[self.group_end]
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        gained = np.diff(np.concatenate([[0.0], tp]))
        return float((gained * prec).sum() / pos)


def day_blocks(times: pl.Series, block_minutes: int = 1440) -> np.ndarray:
    """Block id per row: consecutive blocks of ``block_minutes`` (default one day)."""
    d = times.dt.replace_time_zone(None).dt.truncate(f"{int(block_minutes)}m").to_numpy()
    return np.unique(d, return_inverse=True)[1]


def boot_weights(blocks: np.ndarray, n_boot: int, seed: int = 0):
    """Yield row weights for each bootstrap sample (days drawn with replacement)."""
    nb = blocks.max() + 1 if len(blocks) else 0
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        yield counts[blocks]


def ap_with_ci(score: np.ndarray, y: np.ndarray, blocks: np.ndarray, n_boot: int = 200,
               seed: int = 0, alpha: float = 0.05) -> dict:
    s = SortedScore(score, y)
    est = s.ap()
    stats = np.array([s.ap(w) for w in boot_weights(blocks, n_boot, seed)])
    stats = stats[np.isfinite(stats)]
    return {"pr_auc": est,
            "ci_low": float(np.quantile(stats, alpha / 2)) if len(stats) else float("nan"),
            "ci_high": float(np.quantile(stats, 1 - alpha / 2)) if len(stats) else float("nan")}


def paired_difference(a: np.ndarray, b: np.ndarray, y: np.ndarray, blocks: np.ndarray,
                      n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> dict:
    """PR-AUC(a) - PR-AUC(b) on the SAME rows, resampling the same days for both.
    Rows where either score is missing are dropped from both."""
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(y)
    sa, sb = SortedScore(np.where(ok, a, np.nan), y), SortedScore(np.where(ok, b, np.nan), y)
    est = sa.ap() - sb.ap()
    d = np.array([sa.ap(w) - sb.ap(w) for w in boot_weights(blocks, n_boot, seed)])
    d = d[np.isfinite(d)]
    return {"diff": est, "a": sa.ap(), "b": sb.ap(), "rows": int(ok.sum()),
            "ci_low": float(np.quantile(d, alpha / 2)) if len(d) else float("nan"),
            "ci_high": float(np.quantile(d, 1 - alpha / 2)) if len(d) else float("nan"),
            "share_a_better": float((d > 0).mean()) if len(d) else float("nan")}
