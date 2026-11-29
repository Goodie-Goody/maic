"""Causal stress events and the v2 forecasting target.

Plain-English definition (all parameters live in ``EventConfig``):

1. Take a liquidity measure, e.g. ILLIQ over 300 s.
2. Its threshold at time t is a quantile (1st percentile for depth, which
   should not fall; 99th for spread, which should not rise) of
   that measure over the PAST lookback window only (e.g. the last 7 days),
   recomputed every ``refresh_minutes``. No future data, no full-sample fit.
3. A stress EVENT starts when the measure stays past its threshold for at
   least ``min_duration_minutes``, and at least ``cooldown_minutes`` have
   passed since the previous event ended.
4. TARGET at time t = 1 if an event STARTS in (t, t + horizon]. Rows already
   inside an event are set to null (you cannot forecast an onset you are in),
   and so are rows whose horizon runs past the end of the data.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from maic.config import EventConfig
from maic.timegrid import episodes


def causal_threshold(times: np.ndarray, values: np.ndarray, quantile: float,
                     lookback_minutes: float, refresh_minutes: float = 60,
                     min_history: int = 100) -> np.ndarray:
    """Threshold for each row from values strictly BEFORE the last refresh point.

    ``times`` must be sorted (numpy datetime64). Each refresh point r uses the
    values with time in [r - lookback, r). Rows between refresh points reuse
    the latest threshold. NaN until ``min_history`` values exist.
    """
    t = times.astype("datetime64[s]").astype(np.int64)
    v = np.asarray(values, dtype=float)
    look, step = int(lookback_minutes * 60), int(refresh_minutes * 60)
    out = np.full(len(v), np.nan)
    if len(v) == 0:
        return out
    first = t[0] - (t[0] % step) + step
    refresh = np.arange(first, t[-1] + step, step)
    lo = np.searchsorted(t, refresh - look, side="left")
    hi = np.searchsorted(t, refresh, side="left")
    thr = np.full(len(refresh), np.nan)
    for k in range(len(refresh)):
        window = v[lo[k]:hi[k]]
        window = window[np.isfinite(window)]
        if len(window) >= min_history:
            thr[k] = np.quantile(window, quantile)
    idx = np.searchsorted(refresh, t, side="right") - 1   # latest refresh at or before t
    valid = idx >= 0
    out[valid] = thr[idx[valid]]
    return out


def detect_events(df: pl.DataFrame, cfg: EventConfig, bar_seconds: int,
                  refresh_minutes: float = 60, min_history: int = 100) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Returns (rows with threshold / above / in_event, table of events per asset)."""
    rows, events = [], []
    for part in df.partition_by("asset", maintain_order=True):
        part = part.sort("time")
        thr = causal_threshold(part["time"].to_numpy(), part[cfg.measure].to_numpy(),
                               cfg.quantile, cfg.lookback_minutes, refresh_minutes, min_history)
        cmp = (pl.col(cfg.measure) < pl.col("threshold")) if cfg.direction == "below" \
            else (pl.col(cfg.measure) > pl.col("threshold"))
        part = part.with_columns(pl.Series("threshold", thr)).with_columns(
            cmp.fill_null(False).alias("past_threshold")
        )
        eps = episodes(part, "past_threshold", bar_seconds=bar_seconds)
        eps = eps.filter(pl.col("duration_s") >= cfg.min_duration_minutes * 60).sort("start")
        # cooldown: drop a run that starts too soon after the previous kept event ended
        kept, last_end = [], None
        for r in eps.iter_rows(named=True):
            end = r["start"] + timedelta(seconds=float(r["duration_s"]))
            if last_end is None or (r["start"] - last_end).total_seconds() >= cfg.cooldown_minutes * 60:
                kept.append({"asset": r["asset"], "start": r["start"], "end": end,
                             "duration_s": r["duration_s"]})
                last_end = end
        ev = pl.DataFrame(kept, schema={"asset": pl.String, "start": part.schema["time"],
                                         "end": part.schema["time"], "duration_s": pl.Float64})
        in_event = np.zeros(part.height, dtype=bool)
        tt = part["time"].to_numpy()
        for s, e in zip(ev["start"].to_numpy(), ev["end"].to_numpy()):
            in_event |= (tt >= s) & (tt < e)
        rows.append(part.with_columns(pl.Series("in_event", in_event)))
        events.append(ev)
    return pl.concat(rows), pl.concat(events)


def onset_target(rows: pl.DataFrame, events: pl.DataFrame, horizon_minutes: float,
                 exclude_in_event: bool = True) -> pl.DataFrame:
    """Add ``target`` = 1 if an event starts in (t, t + horizon], per asset."""
    h = np.timedelta64(int(horizon_minutes * 60), "s")
    parts = []
    for part in rows.partition_by("asset", maintain_order=True):
        asset = part["asset"][0]
        starts = np.sort(events.filter(pl.col("asset") == asset)["start"].to_numpy())
        t = part["time"].to_numpy()
        if len(starts):
            idx = np.searchsorted(starts, t, side="right")      # first start strictly after t
            nxt = starts[np.minimum(idx, len(starts) - 1)]
            target = (idx < len(starts)) & (nxt <= t + h)
        else:
            target = np.zeros(len(t), dtype=bool)
        valid = t + h <= t[-1]                                  # horizon fully observed
        if exclude_in_event and "in_event" in part.columns:
            valid &= ~part["in_event"].to_numpy()
        tgt = np.where(valid, target.astype(float), np.nan)
        parts.append(part.with_columns(pl.Series("target", tgt).fill_nan(None).cast(pl.Int8)))
    return pl.concat(parts)


def build_event_labels(features: pl.DataFrame, cfg: EventConfig, bar_seconds: int,
                       refresh_minutes: float = 60, min_history: int = 100):
    rows, events = detect_events(features.select("time", "asset", cfg.measure), cfg, bar_seconds,
                                 refresh_minutes, min_history)
    labels = onset_target(rows, events, cfg.horizon_minutes)
    return labels.select("time", "asset", "threshold", "in_event", "target"), events
