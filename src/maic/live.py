"""Run a frozen model on new minutes, and keep an honest log of its warnings.

    bundle   everything needed to score: model, cut, input names, config, versions
    score    every minute, from past data only, before any outcome is attached
    alarms   at a fixed alarm budget, each day's cut set by the previous seven days
    ledger   append-only: what was warned, and when it was written down
    resolve  later, in a separate table: event / repeat / false / unknown / pending

Rules: docs/results/CRASH_ROBUST_DESIGN.md. The training pipeline drops minutes whose
label is unknown before scoring them; a live system cannot, so nothing here reads a label
until ``resolve``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl

from maic import io
from maic.config import EventConfig, ExperimentConfig
from maic.evaluate.metrics import warnings_table
from maic.labels.events import stress_labels

FORMAT = 1
SCORES = ("model", "depth_rule", "model_or_rule")


# ---- bundle ----------------------------------------------------------------

def make_bundle(cfg: ExperimentConfig, fitted: dict, cols: list[str], df: pl.DataFrame, train_cut) -> dict:
    import sklearn
    import xgboost
    key = "symbol" if "symbol" in df.columns else "asset"
    coins = dict(df.select(key, "asset_id").unique().iter_rows()) if "asset_id" in df.columns else None
    return {"format": FORMAT, "name": cfg.name, "config": cfg, "columns": list(cols), "coins": coins,
            "train_cut": train_cut, "versions": {"xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__},
            **{k: fitted.get(k) for k in ("model", "cut", "cut_or", "ref_model", "ref_rule")}}


def save_bundle(bundle: dict, path: str) -> str:
    """Write the bundle and return its id (the start of its SHA-256)."""
    import joblib
    buf = BytesIO()
    joblib.dump(bundle, buf, compress=3)
    io.write_bytes(buf.getvalue(), path)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


def load_bundle(path: str) -> dict:
    """Only load bundles you made or trust: the file is a pickle and can run code.
    Refuses another XGBoost version, which would change the scores (ITERATIONS.md, 19 Dec 2026)."""
    import joblib
    import xgboost
    raw = io.read_bytes(path)
    b = joblib.load(BytesIO(raw))
    if b.get("format") != FORMAT:
        raise ValueError(f"unknown bundle format {b.get('format')!r}")
    if b["versions"]["xgboost"] != xgboost.__version__:
        raise RuntimeError(f"bundle was made with xgboost {b['versions']['xgboost']}, this is {xgboost.__version__}")
    b["id"] = hashlib.sha256(raw).hexdigest()[:16]
    return b


# ---- input -----------------------------------------------------------------

def read_minutes(root: str, asset: str, since: datetime | None = None) -> pl.DataFrame:
    """1-minute features of one series, from this pipeline's store ({root}/features/{asset}/)
    or from a local copy of Crypto LOB Features ({root}/spot/{venue}/{SYMBOL}/)."""
    venue, symbol = asset.split(".")
    files = io.list_parquet(io.join(root, "features", asset)) or io.list_parquet(io.join(root, "spot", venue, symbol))
    if not files:
        raise FileNotFoundError(f"no minute features for {asset} under {root}")
    f = pl.concat([io.read_parquet(p) for p in files], how="diagonal_relaxed")
    f = f.with_columns(pl.lit(asset).alias("asset"), pl.lit(venue).alias("venue"), pl.lit(symbol).alias("symbol"))
    if "qc_book_outage_s" in f.columns:          # during an outage some columns repeat the last known book
        f = f.with_columns(pl.when(pl.col("qc_book_outage_s").fill_null(0) > 0).then(0.0)
                           .otherwise(pl.col("qc_book_valid_frac")).alias("qc_book_valid_frac"))
    if since is not None:
        f = f.filter(pl.col("time") > since)
    return f.unique("time", keep="last").sort("time")


# ---- score -----------------------------------------------------------------

def score_minutes(bundle: dict, feats: pl.DataFrame) -> pl.DataFrame:
    """Scores for every minute of ``feats`` (one or more series), past data only.

    ``eligible`` = the minute can be judged and no stress run is under way (a run counts from
    its ``min_duration``-th minute, when it is first known to be one). Scores of minutes that
    cannot be judged are null. Give at least 8 days of history before the first minute you need."""
    from maic.experiment import (FEATURE_LINE_MEASURE, add_inputs, depth_rule_score, fix_known_feature_issues,
                                 input_matrix, model_or_rule_score)
    cfg: ExperimentConfig = bundle["config"]
    bs = cfg.features.bar_seconds
    if cfg.events.measure != FEATURE_LINE_MEASURE:
        raise ValueError(f"live scoring supports the main target only ({FEATURE_LINE_MEASURE})")
    parts = []
    for f in feats.partition_by("asset", maintain_order=True):
        lab, _ = stress_labels(f, cfg.events, bs)               # keep only its past-only columns
        parts.append(f.join(lab.select("time", "measure", "threshold", "known", "past_threshold"),
                            on="time", how="inner"))
    df = fix_known_feature_issues(pl.concat(parts, how="diagonal_relaxed")).sort("asset", "time")
    if bundle["coins"] is not None:
        key = "symbol" if "symbol" in df.columns else "asset"
        df = df.with_columns(pl.col(key).replace_strict(bundle["coins"], return_dtype=pl.Int64).alias("asset_id"))
    df = add_inputs(cfg, df)
    missing = [c for c in bundle["columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"the model needs inputs this source does not have: {missing}")
    known = df["known"].to_numpy()
    m = bundle["model"].predict_proba(input_matrix(df, bundle["columns"]))[:, 1].astype(float)
    r = depth_rule_score(cfg, df)
    out = {"model": m, "depth_rule": r}
    if bundle["ref_model"] is not None:
        out["model_or_rule"] = model_or_rule_score(m, r, bundle["ref_model"], bundle["ref_rule"])
    need = max(1, int(round(cfg.events.min_duration_minutes * 60 / bs)))
    run = pl.col("past_threshold").cast(pl.Int8).rolling_sum(need).over("asset").fill_null(0) == need
    span = (pl.col("time") - pl.col("time").shift(need - 1).over("asset")) == pl.duration(seconds=(need - 1) * bs)
    return df.select("time", "asset", "measure", "threshold", "known",
                     (pl.col("known") & ~(run & span.fill_null(False))).alias("eligible")).with_columns(
        [pl.Series(k, np.where(known & np.isfinite(v), v, np.nan)).fill_nan(None) for k, v in out.items()])


def daily_cuts(scores: pl.DataFrame, col: str, budget_pct: float = 1.0, n_assets: int | None = None,
               bar_seconds: int = 60, days: int = 7, min_coverage: float = 0.8) -> pl.DataFrame:
    """One cut per UTC day: the (100 - budget) percentile of the previous ``days`` complete days.
    Days without enough history are left out."""
    n_assets = n_assets or scores["asset"].n_unique()
    s = scores.filter(pl.col("eligible") & pl.col(col).is_not_null()).select(
        (pl.col("time").dt.epoch("s") // 86400).alias("d"), pl.col(col).alias("s")).sort("d")
    d, v = s["d"].to_numpy(), s["s"].to_numpy()
    all_days = (scores["time"].dt.epoch("s") // 86400).unique().sort().to_list()
    rows = []
    for day in all_days:
        lo, hi = np.searchsorted(d, [day - days, day])
        if hi - lo >= min_coverage * n_assets * days * 86400 / bar_seconds:
            rows.append((day, float(np.quantile(v[lo:hi], 1 - budget_pct / 100, method="inverted_cdf"))))
    return pl.DataFrame(rows, schema={"day": pl.Int64, "cut": pl.Float64}, orient="row")


def find_alarms(bundle: dict, scores: pl.DataFrame, col: str = "model", budget_pct: float = 1.0,
                n_assets: int | None = None) -> pl.DataFrame:
    """Alarms under the live rule. A minute warns when its score is above the day's cut; the
    alarm fires once the warning has held for ``warning_min_minutes``."""
    cfg: ExperimentConfig = bundle["config"]
    bs = cfg.features.bar_seconds
    fallback = {"model": bundle["cut"], "model_or_rule": bundle["cut_or"]}.get(col)
    cuts = daily_cuts(scores, col, budget_pct, n_assets, bs)
    d = scores.with_columns((pl.col("time").dt.epoch("s") // 86400).alias("day")).join(cuts, on="day", how="left")
    late = pl.lit(fallback, dtype=pl.Float64)
    warn = pl.when(pl.col("cut").is_not_null()).then(pl.col(col) > pl.col("cut")).otherwise(pl.col(col) >= late)
    d = d.with_columns((pl.col("eligible") & warn).fill_null(False).cast(pl.Float64).alias("prob"),
                       pl.when(pl.col("cut").is_not_null()).then(pl.lit("rolling")).otherwise(pl.lit("training"))
                       .alias("cut_source"),
                       pl.col("cut").fill_null(late)).sort("asset", "time")
    w = warnings_table(d, 0.5, cfg.warning_min_minutes, bs)
    return w.select("asset", pl.col("fire_time")).join(
        d.select("asset", pl.col("time").alias("fire_time"), pl.col(col).alias("score"), "cut", "cut_source"),
        on=["asset", "fire_time"], how="left").sort("fire_time", "asset")


# ---- ledger ----------------------------------------------------------------

def _iso(t: datetime) -> str:
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc).isoformat()


def read_ledger(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def append_run(path: str | Path, bundle_id: str, col: str, scores: pl.DataFrame, alarms: pl.DataFrame,
               now: datetime | None = None) -> dict:
    """Append this run's new alarms. Minutes already covered by an earlier run are never
    revisited: an alarm that appears there later (the source revised its data) is counted, not added."""
    now = now or datetime.now(timezone.utc)
    seen = {}
    for r in read_ledger(path):
        if r["type"] == "run" and (r["bundle"], r["score"]) == (bundle_id, col):
            seen |= {a: max(t, seen.get(a, "")) for a, t in r["covered_to"].items()}
    logged = {(r["asset"], r["fire_time"]) for r in read_ledger(path)
              if r["type"] == "alarm" and (r["bundle"], r["score"]) == (bundle_id, col)}
    lines, revised = [], 0
    for a in alarms.iter_rows(named=True):
        t = _iso(a["fire_time"])
        if (a["asset"], t) in logged:
            continue
        if t <= seen.get(a["asset"], ""):
            revised += 1
            continue
        lines.append({"type": "alarm", "bundle": bundle_id, "score": col, "asset": a["asset"], "fire_time": t,
                      "value": a["score"], "cut": a["cut"], "cut_source": a["cut_source"], "logged_at": _iso(now)})
    last = scores.group_by("asset").agg(pl.col("time").max())
    run = {"type": "run", "bundle": bundle_id, "score": col, "logged_at": _iso(now), "new_alarms": len(lines),
           "revised_ignored": revised,
           "covered_to": {a: max(_iso(t), seen.get(a, "")) for a, t in sorted(last.iter_rows())}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(x) + "\n" for x in [*lines, run]))
    return run


# ---- outcomes --------------------------------------------------------------

def outcomes(times: pl.DataFrame, feats: pl.DataFrame, events: EventConfig, bar_seconds: int = 60) -> pl.DataFrame:
    """What followed each (asset, time) within the horizon:

    event    a clean event started          repeat   a new run started inside the cooldown
    unknown  neither, and part of the horizon cannot be judged
    pending  neither yet, and the horizon has not ended      false   none of these"""
    H = int(round(events.horizon_minutes * 60 / bar_seconds))
    parts = []
    for asset, rows in ((a[0], g) for a, g in times.group_by("asset", maintain_order=True)):
        f = feats.filter(pl.col("asset") == asset)
        if f.is_empty():
            parts.append(rows.with_columns(pl.lit("unknown").alias("outcome")))
            continue
        lab, first = stress_labels(f, replace(events, repeats="calm"), bar_seconds)
        _, every = stress_labels(f, replace(events, repeats="stress"), bar_seconds)
        grid = lab["time"].dt.epoch("s").to_numpy()
        at = lambda e: np.searchsorted(grid, e["start"].dt.epoch("s").to_numpy())  # noqa: E731
        n = len(grid)
        clean, rep, unk = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
        unk[:n] = ~lab["known"].to_numpy()
        clean[at(first.filter(~pl.col("start_censored")))] = 1
        again = every.join(first.select("start"), on="start", how="anti")
        rep[at(again.filter(~pl.col("start_censored")))] = 1
        unk[at(every.filter(pl.col("start_censored")))] = 1
        cum = [np.concatenate([[0], np.cumsum(x[:n])]) for x in (clean, rep, unk)]
        k = ((rows["time"].dt.epoch("s").to_numpy() - grid[0]) // bar_seconds).astype(np.int64)
        lo, hi = np.clip(k + 1, 0, n), np.clip(k + H + 1, 0, n)
        c, r, u = (x[hi] - x[lo] > 0 for x in cum)
        o = np.select([(k < 0) | (k >= n), c, r, k + H >= n, u],
                      ["unknown", "event", "repeat", "pending", "unknown"], "false")
        parts.append(rows.with_columns(pl.Series("outcome", o)))
    return pl.concat(parts) if parts else times.with_columns(pl.lit(None, pl.String).alias("outcome"))


def resolve(ledger: list[dict], feats: pl.DataFrame, cfg: ExperimentConfig) -> pl.DataFrame:
    """Every logged alarm with its outcome, and whether it was logged after its horizon ended."""
    al = [r for r in ledger if r["type"] == "alarm"]
    if not al:
        return pl.DataFrame()
    t = pl.DataFrame(al, infer_schema_length=None).drop("type").with_columns(
        pl.col("fire_time", "logged_at").str.to_datetime(time_unit="us", time_zone="UTC")).rename({"fire_time": "time"})
    t = outcomes(t, feats, cfg.events, cfg.features.bar_seconds)
    end = pl.col("time") + timedelta(minutes=cfg.events.horizon_minutes)
    return t.with_columns((pl.col("logged_at") >= end).alias("late")).rename({"time": "fire_time"})
