"""Sliding windows for sequence models, built per asset.

v1 slid a 60-row window over the pooled, time-sorted table, so each "sequence"
was ~20 timestamps x 3 different coins (bug B4). Here windows are cut inside
each asset, and a window is skipped if it crosses a gap in the time grid.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def make_sequences(df: pl.DataFrame, feature_cols: list[str], label_col: str,
                   seq_len: int, bar_seconds: int):
    """Returns X (N, seq_len, F), y (N,), index DataFrame(time, asset) of each window's LAST row."""
    Xs, ys, idx = [], [], []
    for part in df.partition_by("asset", maintain_order=True):
        part = part.sort("time")
        X = part.select(feature_cols).to_numpy().astype(np.float32)
        y = part[label_col].to_numpy()
        t = part["time"].to_numpy().astype("datetime64[s]").astype(np.int64)
        if len(part) < seq_len:
            continue
        # window ending at i is valid if its time span is exactly (seq_len-1) bars and label exists
        ends = np.arange(seq_len - 1, len(part))
        span_ok = (t[ends] - t[ends - seq_len + 1]) == (seq_len - 1) * bar_seconds
        lab_ok = ~np.isnan(y[ends].astype(float))
        ends = ends[span_ok & lab_ok]
        win = np.lib.stride_tricks.sliding_window_view(X, (seq_len, X.shape[1]))[:, 0]
        Xs.append(win[ends - seq_len + 1])
        ys.append(y[ends])
        idx.append(part[ends.tolist()].select("time", "asset"))
    if not Xs:
        return np.empty((0, seq_len, len(feature_cols))), np.empty(0), pl.DataFrame()
    return np.concatenate(Xs), np.concatenate(ys), pl.concat(idx)
