"""run_experiment(config) -- the single entry point.

Reads features + labels from the store, joins them on (asset, time), runs
every walk-forward fold, and writes for each fold:

    {results}/{name}/fold_{k}/predictions.parquet   time, asset, y_true, prob, model, fold
    {results}/{name}/metrics.json                    model + baselines, per fold
    {results}/{name}/config.yaml                     exact config used

One config file = one table in the paper. To run "experiment B that is 75%
like A", copy A's YAML and change the 25%.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from maic import io
from maic.baselines import (_pct, base_rate, clock_score, combined_score, fit_cut,
                            hmm_score, recent_events_score, rule_score)
from maic.calendar import DEFAULT_WINDOWS, horizon_touches_windows, scheduled_events
from maic.config import ExperimentConfig, load_config
from maic.evaluate.metrics import classification_metrics, event_metrics
from maic.features.build import model_feature_columns
from maic.models import make_model, prediction_table
from maic.splits import make_folds, split

LABEL_SIDE_COLUMNS = {"measure", "threshold", "feature_line", "in_event", "target", "regime", "p_stress", "fold"}


def fix_known_feature_issues(f: pl.DataFrame) -> pl.DataFrame:
    """Repairs for feature files built before a fix (see docs/DATA_REPORT.md):
    size_HHI must lie in [0, 1] (rolling-sum rounding made a few values < 0)."""
    hhi = [c for c in f.columns if c.startswith("size_HHI_")]
    return f.with_columns([pl.col(c).clip(0.0, 1.0) for c in hhi]) if hhi else f


def _locked(cfg: ExperimentConfig, asset: str) -> bool:
    return not cfg.unlock_holdout and asset.split(".")[0] in set(cfg.holdout_venues or [])


def _read_table(root: str, kind: str, asset: str, columns: list[str] | None) -> pl.DataFrame:
    if columns is None:
        return io.read_asset_table(root, kind, asset)
    files = io.list_parquet(io.join(root, kind, asset))
    if not files:
        raise FileNotFoundError(f"no {kind} files for {asset} under {root}")
    return pl.concat([io.read_parquet(f, columns=columns, only_existing=True) for f in files],
                     how="diagonal_relaxed").sort("time")


def load_dataset(cfg: ExperimentConfig, columns: list[str] | None = None) -> pl.DataFrame:
    """Features joined with labels. Locked venues are not even read. With
    ``columns``, only those feature columns (plus ids) are read."""
    frames = []
    cols = None if columns is None else sorted({"time", "asset", "venue", "symbol", *columns})
    for asset in cfg.assets:
        if _locked(cfg, asset):
            continue
        f = fix_known_feature_issues(_read_table(cfg.data_root, cfg.features_dir, asset, cols))
        if "venue" not in f.columns:
            f = f.with_columns(pl.lit(asset.split(".")[0]).alias("venue"))
        lab = io.read_asset_table(cfg.data_root, cfg.labels_dir, asset)
        lab = lab.select(["time", "asset"] + [c for c in lab.columns if c in LABEL_SIDE_COLUMNS])
        if "relative" in cfg.feature_groups and cfg.labels_dir != cfg.feature_line_labels_dir:
            # robustness targets: the model's INPUTS stay those of the main study, so the
            # "depth vs its stress line" input uses the MAIN target's line
            main = io.read_asset_table(cfg.data_root, cfg.feature_line_labels_dir, asset)
            lab = lab.join(main.select("time", "asset", pl.col("threshold").alias("feature_line")),
                           on=["asset", "time"], how="left")
        frames.append(f.join(lab, on=["asset", "time"], how="inner"))
    df = pl.concat(frames, how="diagonal_relaxed").sort("asset", "time")
    # Coin identity is a feature; venue identity is NOT (the held-out venue
    # would otherwise be an unseen category).
    key = "symbol" if "symbol" in df.columns else "asset"
    coins = sorted(df[key].unique().to_list())
    if len(coins) > 1:
        df = df.with_columns(pl.col(key).replace_strict({c: i for i, c in enumerate(coins)}).alias("asset_id"))
    return df


def apply_lock_box(cfg: ExperimentConfig, df: pl.DataFrame) -> pl.DataFrame:
    """Drop held-out venues unless the config explicitly unlocks them."""
    if cfg.unlock_holdout or "venue" not in df.columns or not cfg.holdout_venues:
        return df
    return df.filter(~pl.col("venue").is_in(cfg.holdout_venues))


def load_events(cfg: ExperimentConfig) -> pl.DataFrame | None:
    frames = []
    for asset in cfg.assets:
        p = io.join(cfg.data_root, cfg.events_dir, f"{asset}.parquet")
        if io.exists(p):
            frames.append(io.read_parquet(p))
    return pl.concat(frames) if frames else None


CLOCK_COLUMNS = ["clock_day_sin", "clock_day_cos", "clock_fri", "clock_sat", "clock_sun"]


def add_clock_features(df: pl.DataFrame) -> pl.DataFrame:
    """New York time of day (as a circle) and day type: the information the
    clock baseline uses, so models start with at least as much."""
    from maic.calendar import ny_clock
    m, wd = ny_clock(df["time"])
    ang = 2 * np.pi * m / 1440
    return df.with_columns(pl.Series("clock_day_sin", np.sin(ang)), pl.Series("clock_day_cos", np.cos(ang)),
                           pl.Series("clock_fri", (wd == 4).astype(np.int8)),
                           pl.Series("clock_sat", (wd == 5).astype(np.int8)),
                           pl.Series("clock_sun", (wd == 6).astype(np.int8)))


FEATURE_LINE_MEASURE = "book_depth_2bps_min"   # inputs are fixed, whatever the target
REL_BOOK = ["book_depth_1bps_min", "book_depth_2bps_min", "book_depth_5bps_min", "book_depth_2bps_mean",
            "book_spread_bps_mean"]
REL_TRADE = ["RV_60s", "RV_300s", "intensity_300s", "volume", "ILLIQ_300s"]


def _rolling_mean_by(expr: pl.Expr, window: str, min_n: int) -> pl.Expr:
    try:                                                   # polars >= 1.21
        return expr.rolling_mean_by("time", window_size=window, min_samples=min_n, closed="left")
    except TypeError:
        return expr.rolling_mean_by("time", window_size=window, min_periods=min_n, closed="left")


def add_relative_features(df: pl.DataFrame, groups: set[str], measure: str = "book_depth_2bps_min",
                          bar_seconds: int = 60, empty_book: str = "missing") -> pl.DataFrame:
    """Each input compared with ITS OWN recent normal (past only), so the model
    sees "unusually thin / busy for this series right now" instead of raw
    dollars that mean different things per coin and per month:

      rel_X        log(X) minus the mean of log(X) over the previous 7 days (this series)
      rel_depth_vs_line   log(depth 2 bps / its stress line)  [book]
      rel_depth_chg_5m / _15m   change of log depth 2 bps over the last 5 / 15 minutes  [book]

    Names start with "relbook_" or "reltrade_" so they follow the book / trade groups.

    ``empty_book="floor"``: a depth under 1 USDT counts as 1 USDT, so an empty book reads as
    extreme instead of as a missing value. The 7-day normal never includes empty minutes."""
    if empty_book not in ("missing", "floor"):
        raise ValueError(f"empty_book must be 'missing' or 'floor', got {empty_book!r}")

    def now(c: str) -> pl.Expr:
        if empty_book == "floor" and "depth" in c:
            return pl.col(c).clip(lower_bound=1.0).log()            # null (not covered) stays null
        return pl.when(pl.col(c) > 0).then(pl.col(c).log()).otherwise(None)

    cols = (REL_BOOK if "book" in groups else []) + (REL_TRADE if "trade" in groups else [])
    cols = [c for c in cols if c in df.columns]
    df = df.sort("asset", "time")
    lg = {c: pl.when(pl.col(c) > 0).then(pl.col(c).log()).otherwise(None) for c in cols}
    exprs = []
    for c in cols:
        prefix = "relbook_" if c.startswith("book_") else "reltrade_"
        base = _rolling_mean_by(lg[c], "7d", 1440).over("asset")
        exprs.append((now(c) - base).alias(prefix + c.removeprefix("book_")))
    if "book" in groups and measure in df.columns:
        ld = now(measure)
        line = "feature_line" if "feature_line" in df.columns else "threshold"
        if line in df.columns:
            exprs.append(pl.when(pl.col(line) > 0).then(ld - pl.col(line).log())
                         .otherwise(None).alias("relbook_depth_vs_line"))
        for k in (5, 15):
            nb = max(1, int(round(k * 60 / bar_seconds)))            # k minutes in bars
            past = ld.shift(nb).over("asset")
            gap_ok = (pl.col("time") - pl.col("time").shift(nb).over("asset")) == pl.duration(minutes=k)
            exprs.append(pl.when(gap_ok).then(ld - past).otherwise(None).alias(f"relbook_depth_chg_{k}m"))
    return df.with_columns(exprs)


def feature_columns(cfg: ExperimentConfig, df: pl.DataFrame) -> list[str]:
    if cfg.feature_columns:
        return list(cfg.feature_columns)
    cols = model_feature_columns(df, tuple(cfg.drop_feature_prefixes),
                                 extra_exclude=LABEL_SIDE_COLUMNS | {cfg.label_column})
    groups = set(cfg.feature_groups)
    unknown = groups - {"trade", "book", "clock", "relative"}
    if unknown:
        raise ValueError(f"unknown feature_groups {unknown}")
    keep = []
    for c in cols:
        is_clock = c.startswith("clock_")
        is_book = c.startswith("book_")
        if c.startswith(("relbook_", "reltrade_")):
            if "relative" in groups:
                keep.append(c)
        elif is_clock:
            if "clock" in groups:
                keep.append(c)
        elif (is_book and "book" in groups) or (not is_book and "trade" in groups) or c == "asset_id":
            keep.append(c)
    return keep


BASELINE_COLUMNS = ["RV_300s", "book_depth_2bps_min"]


def needed_columns(cfg: ExperimentConfig) -> list[str] | None:
    """Feature columns to read. None = all (a model needs them)."""
    if cfg.model.name != "none":
        return None
    from maic.labels.hmm import HMM_FEATURES_V1
    cols = {c for c, _ in cfg.baseline_rules} | {cfg.events.measure} | set(BASELINE_COLUMNS)
    if "hmm" in cfg.baselines:
        cols |= set(HMM_FEATURES_V1)
    return sorted(cols)


def depth_rule_score(cfg: ExperimentConfig, df: pl.DataFrame) -> np.ndarray:
    """The state rule: depth relative to its own stress line, higher = more alarming."""
    col = "measure" if "measure" in df.columns else cfg.events.measure        # same scale as threshold
    sign = -1.0 if cfg.events.direction == "below" else 1.0               # stress = further past the line
    return (sign * (df[col] / df["threshold"]).cast(pl.Float64)).fill_null(np.nan).to_numpy()


def score_baselines(cfg: ExperimentConfig, train: pl.DataFrame, test: pl.DataFrame,
                    events: pl.DataFrame | None) -> dict:
    """name -> (training targets used for the cut, training scores, test scores)."""
    y = cfg.label_column
    ytr = train[y].cast(pl.Float64).to_numpy()
    out = {}
    for name in cfg.baselines:
        if name == "base_rate":
            out[name] = (ytr, base_rate(ytr, train.height), base_rate(ytr, test.height))
        elif name == "clock":
            a, b = clock_score(train, test, y)
            out[name] = (ytr, a, b)
        elif name.startswith("rule:"):                       # rule:COLUMN:above|below
            _, col, d = name.split(":")
            out[name] = (ytr, rule_score(train, col, d), rule_score(test, col, d))
        elif name == "depth_vs_threshold":                   # depth / its own stress threshold
            out[name] = (ytr, depth_rule_score(cfg, train), depth_rule_score(cfg, test))
        elif name == "combined":
            a, b = combined_score(train, test, cfg.baseline_rules)
            out[name] = (ytr, a, b)
        elif name in ("recent_same", "recent_other"):
            scope = name.split("_")[1]
            w = 360 if scope == "same" else 15
            conf = cfg.events.min_duration_minutes
            out[name] = (ytr, recent_events_score(train, events, w, conf, scope),
                         recent_events_score(test, events, w, conf, scope))
        elif name == "hmm":
            tr_used, a, b = hmm_score(train, test)
            out[name] = (tr_used[y].cast(pl.Float64).to_numpy() if tr_used.height else np.zeros(0), a, b)
        else:
            raise ValueError(f"unknown baseline {name!r}")
    return out


def _score_report(cfg, name, test, yte, score, cut, unsched, ev_all, ev_un) -> dict:
    pred = test.select("time", "asset").with_columns(pl.Series("prob", score).fill_nan(None))
    pred = pred.drop_nulls("prob")
    r = {"cut": cut,
         "all": classification_metrics(yte, score, cut),
         "unscheduled": classification_metrics(yte[unsched], score[unsched], cut)}
    if ev_all is not None and pred.height:
        bs = cfg.features.bar_seconds
        r["events_all"] = event_metrics(pred, ev_all, cfg.events.horizon_minutes, cut,
                                        cfg.warning_min_minutes, bs)
        keep = test.select("time", "asset").with_columns(pl.Series("_u", unsched))
        pu = pred.join(keep, on=["time", "asset"]).filter(pl.col("_u")).drop("_u")
        if pu.height:
            r["events_unscheduled"] = event_metrics(pu, ev_un, cfg.events.horizon_minutes, cut,
                                                    cfg.warning_min_minutes, bs)
    return r


def add_inputs(cfg: ExperimentConfig, df: pl.DataFrame) -> pl.DataFrame:
    """Clock and relative inputs, the same for training and for live scoring."""
    if "clock" in cfg.feature_groups:
        df = add_clock_features(df)
    if "relative" in cfg.feature_groups:
        df = add_relative_features(df, set(cfg.feature_groups), FEATURE_LINE_MEASURE, cfg.features.bar_seconds,
                                   cfg.empty_book)
    return df


def input_matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    v = df.select(cols).to_numpy().astype(np.float64)
    return np.where(np.isfinite(v), v, np.nan)


def model_or_rule_score(model_score, rule_score_, ref_model, ref_rule) -> np.ndarray:
    """The higher of two percentiles among validation scores: alarmed when EITHER is."""
    return np.fmax(_pct(ref_model, model_score), _pct(ref_rule, rule_score_))


def fit_model(cfg: ExperimentConfig, train: pl.DataFrame, cols: list[str], train_cut) -> dict:
    """Fit on training data up to a month before ``train_cut``; choose the warning cut on that
    last month (never on test data). With ``refit_full`` the model is then fitted again on all
    training rows and the cut is kept. ``train`` must already be free of null labels."""
    y = cfg.label_column
    val_start = train_cut - timedelta(days=cfg.validation_days)
    gap = timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
    inner = train.filter(pl.col("time") <= val_start - gap)
    val = train.filter(pl.col("time") > val_start)
    if inner.is_empty() or val.is_empty() or inner[y].sum() == 0:
        inner, val = train, train

    def fit(rows):
        yy = rows[y].to_numpy()
        pos = max(yy.sum(), 1)
        m = make_model(cfg.model.name, cfg.model.params, cfg.model.seed,
                       pos_weight=float((len(yy) - pos) / pos), feature_names=cols)
        m.fit(input_matrix(rows, cols), yy)
        return m

    model = fit(inner)
    yval = val[y].to_numpy()
    ref = model.predict_proba(input_matrix(val, cols))[:, 1]
    out = {"cut": fit_cut(ref, yval), "inner_rows": inner.height, "val_rows": val.height}
    if cfg.model_or_rule:
        rule = depth_rule_score(cfg, val)
        out |= {"ref_model": np.sort(ref[np.isfinite(ref)]), "ref_rule": np.sort(rule[np.isfinite(rule)])}
        out["cut_or"] = fit_cut(model_or_rule_score(ref, rule, out["ref_model"], out["ref_rule"]), yval)
    out["model"] = fit(train) if cfg.refit_full else model
    return out


def run_experiment(cfg: ExperimentConfig | str | Path, df: pl.DataFrame | None = None) -> dict:
    if not isinstance(cfg, ExperimentConfig):
        cfg = load_config(cfg)
    df = apply_lock_box(cfg, df if df is not None else load_dataset(cfg, needed_columns(cfg)))
    df = add_inputs(cfg, df)
    if cfg.model.name == "lstm" and (cfg.refit_full or cfg.model_or_rule or cfg.save_models):
        raise ValueError("refit_full, model_or_rule and save_models are not available for the LSTM")
    events = load_events(cfg)
    if events is not None:
        events = events.filter(pl.col("asset").is_in(df["asset"].unique().to_list()))
    clean = events
    if events is not None and "start_censored" in events.columns:
        clean = events.filter(~pl.col("start_censored"))
    windows = cfg.scheduled_windows or DEFAULT_WINDOWS
    clean_un = None
    if clean is not None:
        clean_un = clean.filter(pl.Series(~scheduled_events(clean, windows)))
    has_model = cfg.model.name != "none"
    cols = feature_columns(cfg, df) if has_model else []
    out_dir = io.join(cfg.results_dir, cfg.name)
    locked_tests = set(cfg.test_venues or []) & set(cfg.holdout_venues or [])
    if locked_tests and not cfg.unlock_holdout:
        raise ValueError(f"test_venues {sorted(locked_tests)} are in the lock box: set unlock_holdout")
    folds = make_folds(cfg.split.folds, cfg.events.horizon_minutes, cfg.split.embargo_minutes)
    if not folds:
        raise ValueError("config has no folds")

    results = {"name": cfg.name, "features": cols, "folds": [],
               "venues": sorted(df["venue"].unique().to_list()) if "venue" in df.columns else None,
               "train_venues": cfg.train_venues, "test_venues": cfg.test_venues,
               "holdout_unlocked": cfg.unlock_holdout, "scheduled_windows": windows}
    for fold in folds:
        train, test = split(df, fold)
        if cfg.train_venues is not None:
            train = train.filter(pl.col("venue").is_in(cfg.train_venues))
        if cfg.test_venues is not None:
            test = test.filter(pl.col("venue").is_in(cfg.test_venues))
        train = train.drop_nulls([cfg.label_column])
        test = test.drop_nulls([cfg.label_column])
        if train.is_empty() or test.is_empty() or train[cfg.label_column].sum() == 0:
            results["folds"].append({"fold": fold.number, "skipped": "empty train or test"})
            continue
        ytr = train[cfg.label_column].to_numpy()
        yte = test[cfg.label_column].to_numpy()
        unsched = ~horizon_touches_windows(test["time"], cfg.events.horizon_minutes, windows)
        fr = {"fold": fold.number, "train_rows": int(len(ytr)), "test_rows": int(len(yte)),
              "test_rows_unscheduled": int(unsched.sum()),
              "train_cut": fold.train_cut.isoformat(), "test_start": fold.test_start.isoformat(),
              "scores": {}}
        table = test.select("time", "asset").with_columns(
            pl.Series("y_true", yte).cast(pl.Int8), pl.Series("unscheduled", unsched),
            pl.lit(fold.number).alias("fold"))

        if has_model:
            fitted = {}
            if cfg.model.name == "lstm":
                # sequences per series, built from ALL minutes (also unlabelled ones) up to t
                from maic.models_seq import LSTMModel
                val_start = fold.train_cut - timedelta(days=cfg.validation_days)
                gap = timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
                inner = train.filter(pl.col("time") <= val_start - gap)
                val = train.filter(pl.col("time") > val_start)
                if inner.is_empty() or val.is_empty() or inner[cfg.label_column].sum() == 0:
                    inner, val = train, train
                model = LSTMModel(cfg.model.params, cfg.model.seed).fit(inner, df, cols, cfg.label_column,
                                                                    cfg.features.bar_seconds)
                cut = fit_cut(model.predict_proba(val), val[cfg.label_column].to_numpy())
                prob = model.predict_proba(test)
                n_inner, n_val = inner.height, val.height
            else:
                fitted = fit_model(cfg, train, cols, fold.train_cut)
                model, cut = fitted["model"], fitted["cut"]
                n_inner, n_val = fitted["inner_rows"], fitted["val_rows"]
                prob = model.predict_proba(input_matrix(test, cols))[:, 1]
                if cfg.save_models:
                    from maic.live import make_bundle, save_bundle
                    save_bundle(make_bundle(cfg, fitted, cols, df, fold.train_cut),
                                io.join(out_dir, f"fold_{fold.number}", "model.joblib"))
            pred = prediction_table(test, yte, prob, cfg.model.name, fold.number)
            io.write_parquet(pred, io.join(out_dir, f"fold_{fold.number}", "predictions.parquet"))
            fr["model"] = classification_metrics(yte, prob, cut) | {"cut": cut}
            fr["inner_train_rows"], fr["validation_rows"] = n_inner, n_val
            fr["scores"]["model"] = _score_report(cfg, "model", test, yte.astype(float), prob,
                                                  cut, unsched, clean, clean_un)
            table = table.with_columns(pl.Series("model", prob))
            if cfg.model_or_rule:
                both = model_or_rule_score(prob, depth_rule_score(cfg, test), fitted["ref_model"], fitted["ref_rule"])
                fr["scores"]["model_or_rule"] = _score_report(cfg, "model_or_rule", test, yte.astype(float), both,
                                                              fitted["cut_or"], unsched, clean, clean_un)
                table = table.with_columns(pl.Series("model_or_rule", both))
            imp = getattr(model, "feature_importances_", None)
            if imp is not None:
                fr["importance"] = dict(sorted(zip(cols, map(float, imp)), key=lambda kv: -kv[1])[:25])

        for name in cfg.baselines:
            try:                                  # one failing baseline must not stop the run
                y_cut, s_tr, s_te = score_baselines(replace(cfg, baselines=[name]), train, test, clean)[name]
                s_te = np.where(np.isfinite(s_te), s_te, np.nan)
                s_tr = np.where(np.isfinite(s_tr), s_tr, np.nan)
                cut = fit_cut(s_tr, y_cut) if name != "base_rate" else float("inf")
                fr["scores"][name] = _score_report(cfg, name, test, yte.astype(float), s_te, cut,
                                                   unsched, clean, clean_un)
                table = table.with_columns(pl.Series(name, s_te))
            except Exception as e:                # noqa: BLE001
                import traceback
                fr.setdefault("errors", {})[name] = f"{type(e).__name__}: {e}"
                print(f"[error] fold {fold.number} baseline {name}: {type(e).__name__}: {e}\n"
                      + traceback.format_exc(limit=-3), flush=True)
        io.write_parquet(table, io.join(out_dir, f"fold_{fold.number}", "scores.parquet"))
        results["folds"].append(fr)

    io.write_bytes(json.dumps(results, indent=2, default=str).encode(), io.join(out_dir, "metrics.json"))
    io.write_bytes(yaml.safe_dump(cfg.to_dict(), sort_keys=False).encode(), io.join(out_dir, "config.yaml"))
    return results
