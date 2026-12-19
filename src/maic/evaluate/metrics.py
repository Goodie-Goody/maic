"""What a risk desk cares about, not just F1.

Warnings are computed PER ASSET from a prediction table (time, asset, prob).
A warning "fires" when prob stays above the threshold for ``min_minutes``;
the fire time is the moment you would actually know (v1 dated the warning
at the start of the run, which quietly used the future for continuity).
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from maic.timegrid import episodes, infer_bar_seconds


def classification_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok].astype(int), p[ok]
    pred = p >= threshold
    out = {"n": int(len(y)), "base_rate": float(y.mean()) if len(y) else float("nan"),
           "f1": float(f1_score(y, pred, zero_division=0)),
           "precision": float(precision_score(y, pred, zero_division=0)),
           "recall": float(recall_score(y, pred, zero_division=0))}
    both = len(np.unique(y)) == 2
    out["pr_auc"] = float(average_precision_score(y, p)) if both else float("nan")
    out["roc_auc"] = float(roc_auc_score(y, p)) if both else float("nan")
    return out


def warnings_table(pred: pl.DataFrame, threshold: float, min_minutes: float = 0.0,
                   bar_seconds: int | None = None) -> pl.DataFrame:
    """Fire on the first observed bar satisfying the persistence requirement."""
    bar_seconds = bar_seconds or infer_bar_seconds(pred)
    flagged = pred.select("time", "asset", (pl.col("prob") >= threshold).alias("_w"))
    eps = episodes(flagged, "_w", bar_seconds=bar_seconds)
    need = max(min_minutes * 60, bar_seconds)
    eps = eps.filter(pl.col("duration_s") >= need)
    fire_delay = timedelta(seconds=(int(np.ceil(need / bar_seconds)) - 1) * bar_seconds)
    return eps.with_columns((pl.col("start") + fire_delay).alias("fire_time")).sort("asset", "fire_time")


def lead_time(pred: pl.DataFrame, asset: str, reference_time, lookback_minutes: float,
              threshold: float, min_minutes: float = 0.0, bar_seconds: int | None = None):
    """Minutes between the first warning fired for ``asset`` inside
    [reference - lookback, reference] and the reference time. None if no warning.
    If a warning was already active at the window start, returns ('censored', minutes)."""
    p = pred.filter(pl.col("asset") == asset)
    w = warnings_table(p, threshold, min_minutes, bar_seconds)
    lo = reference_time - timedelta(minutes=lookback_minutes)
    hit = w.filter((pl.col("fire_time") <= reference_time)
                   & (pl.col("start") + pl.duration(seconds=pl.col("duration_s")) > lo))
    if hit.is_empty():
        return None
    first = hit.row(0, named=True)
    minutes = (reference_time - max(first["fire_time"], lo)).total_seconds() / 60
    return ("censored", minutes) if first["fire_time"] < lo else minutes


def event_metrics(pred: pl.DataFrame, events: pl.DataFrame, horizon_minutes: float,
                  threshold: float, min_minutes: float = 0.0, bar_seconds: int | None = None) -> dict:
    """Event-level metrics (fast implementation; see ``event_metrics_reference``)."""
    cutoffs = tuple(k for k in (1, 5, 10, 15, 20, 25) if k <= horizon_minutes)
    return event_metrics_fast(pred, events, horizon_minutes, threshold, min_minutes, bar_seconds,
                              lead_cutoffs=cutoffs)


def event_metrics_reference(pred: pl.DataFrame, events: pl.DataFrame, horizon_minutes: float,
                  threshold: float, min_minutes: float = 0.0, bar_seconds: int | None = None) -> dict:
    """Event-level skill: did a warning fire within ``horizon`` before each event start,
    and how many warnings were followed by an event?"""
    bar_seconds = bar_seconds or infer_bar_seconds(pred)
    h = timedelta(minutes=horizon_minutes)
    w = warnings_table(pred, threshold, min_minutes, bar_seconds)
    span = pred.group_by("asset").agg(pl.col("time").min().alias("t0"), pl.col("time").max().alias("t1"))
    ev = events.join(span, on="asset").filter((pl.col("start") >= pl.col("t0") + h)
                                              & (pl.col("start") <= pl.col("t1")))
    leads, detected = [], 0
    for e in ev.iter_rows(named=True):
        fires = w.filter((pl.col("asset") == e["asset"]) & (pl.col("fire_time") >= e["start"] - h)
                         & (pl.col("fire_time") < e["start"]))
        if fires.height:
            detected += 1
            leads.append((e["start"] - fires["fire_time"].min()).total_seconds() / 60)
    true_alerts = 0
    for f in w.iter_rows(named=True):
        nxt = ev.filter((pl.col("asset") == f["asset"]) & (pl.col("start") > f["fire_time"])
                        & (pl.col("start") <= f["fire_time"] + h))
        true_alerts += int(nxt.height > 0)
    # exposure = minutes actually evaluated (gaps and removed scheduled windows do not count)
    days = pred.height * bar_seconds / 86400
    leads_a = np.array(leads)
    return {
        "n_events": int(ev.height), "events_detected": detected,
        "event_recall": detected / ev.height if ev.height else float("nan"),
        "n_warnings": int(w.height), "true_warnings": true_alerts,
        "warning_precision": true_alerts / w.height if w.height else float("nan"),
        "false_alarms_per_day": (w.height - true_alerts) / days if days else float("nan"),
        "pct_time_in_warning": float((pred["prob"] >= threshold).mean() * 100),
        "median_warning_hours": float(w["duration_s"].median() / 3600) if w.height else 0.0,
        "lead_median_min": float(np.median(leads_a)) if len(leads_a) else float("nan"),
        "lead_iqr_min": (float(np.percentile(leads_a, 25)), float(np.percentile(leads_a, 75)))
        if len(leads_a) else (float("nan"), float("nan")),
    }


def event_metrics_fast(pred: pl.DataFrame, events: pl.DataFrame, horizon_minutes: float,
                       threshold: float, min_minutes: float = 0.0, bar_seconds: int | None = None,
                       *, lead_cutoffs: tuple[int, ...] = ()) -> dict:
    """Same result as ``event_metrics`` but matches warnings and events with
    sorted arrays (searchsorted) instead of a filter per event / per warning,
    so it runs in seconds on millions of rows and tens of thousands of warnings."""
    bar_seconds = bar_seconds or infer_bar_seconds(pred)
    h = np.timedelta64(int(horizon_minutes * 60 * 1e6), "us")
    w = warnings_table(pred, threshold, min_minutes, bar_seconds)
    span = pred.group_by("asset").agg(pl.col("time").min().alias("t0"), pl.col("time").max().alias("t1"))
    hd = timedelta(minutes=horizon_minutes)
    ev = events.join(span, on="asset").filter((pl.col("start") >= pl.col("t0") + hd)
                                              & (pl.col("start") <= pl.col("t1")))
    naive = lambda s: s.dt.replace_time_zone(None).dt.cast_time_unit("us").to_numpy()  # noqa: E731
    leads, detected, true_alerts = [], 0, 0
    for asset in set(ev["asset"].to_list()) | set(w["asset"].to_list()):
        f = np.sort(naive(w.filter(pl.col("asset") == asset)["fire_time"]))
        s = np.sort(naive(ev.filter(pl.col("asset") == asset)["start"]))
        if len(s) and len(f):
            i = np.searchsorted(f, s - h, "left")              # first fire >= start - h
            ok = i < len(f)
            ok[ok] &= f[i[ok]] < s[ok]
            detected += int(ok.sum())
            leads += list(((s[ok] - f[i[ok]]) / np.timedelta64(1, "s") / 60).astype(float))
            j = np.searchsorted(s, f, "right")                 # first start > fire
            okj = j < len(s)
            okj[okj] &= s[j[okj]] <= f[okj] + h
            true_alerts += int(okj.sum())
    # exposure = minutes actually evaluated (gaps and removed scheduled windows do not count)
    days = pred.height * bar_seconds / 86400
    leads_a = np.array(leads)
    if any(not 0 < k <= horizon_minutes for k in lead_cutoffs):
        raise ValueError("Minimum lead must be positive and within the horizon")
    return {
        **{f"event_recall_at_{k}m": float((leads_a >= k).sum()) / ev.height if ev.height else float("nan")
           for k in lead_cutoffs},
        "n_events": int(ev.height), "events_detected": detected,
        "event_recall": detected / ev.height if ev.height else float("nan"),
        "n_warnings": int(w.height), "true_warnings": true_alerts,
        "warning_precision": true_alerts / w.height if w.height else float("nan"),
        "false_alarms_per_day": (w.height - true_alerts) / days if days else float("nan"),
        "pct_time_in_warning": float((pred["prob"] >= threshold).mean() * 100),
        "median_warning_hours": float(w["duration_s"].median() / 3600) if w.height else 0.0,
        "lead_median_min": float(np.median(leads_a)) if len(leads_a) else float("nan"),
        "lead_iqr_min": (float(np.percentile(leads_a, 25)), float(np.percentile(leads_a, 75)))
        if len(leads_a) else (float("nan"), float("nan")),
    }
