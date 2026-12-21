"""Run from the repository root with python -m maic.signal_audit."""
import argparse
import json
from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
import xgboost
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from maic.calendar import DEFAULT_WINDOWS, horizon_touches_windows
from maic.config import load_config
from maic.evaluate.bootstrap import block_bootstrap
from maic.evaluate.metrics import event_metrics
from maic.experiment import (add_clock_features, add_relative_features, feature_columns,
                             load_dataset, load_events, make_folds, make_model, split)


def lagged_signals(df):
    keys = ['symbol', 'time']
    if df.select('venue', *keys).is_duplicated().any():
        raise ValueError('Duplicate venue minute')
    depth = pl.col('relbook_depth_vs_line').fill_nan(None)
    flow = pl.col('OFI_60s')
    lag = df.select('asset', 'symbol', pl.col('time') + pl.duration(minutes=1),
                    depth.alias('past_depth'), flow.alias('past_flow'))
    past = pl.col('past_depth')
    totals = lag.group_by(keys).agg(past.sum().alias('total_depth'), past.count().alias('observed'))
    joined = df.join(lag.drop('symbol'), on=['asset', 'time'], how='left', validate='1:1')
    joined = joined.join(totals, on=keys, how='left', validate='m:1')
    peers = pl.col('observed') - past.is_not_null().cast(pl.UInt32)
    return joined.with_columns(
        pl.when(peers > 0).then((pl.col('total_depth') - past.fill_null(0)) / peers).alias('peer_depth'),
        (depth - pl.col('past_depth')).alias('depth_change'),
        (flow - pl.col('past_flow')).alias('flow_change')).drop('past_depth', 'past_flow', 'observed', 'total_depth')


def calibrated_scores(validation, test, y, depth_validation=None, depth_test=None):
    """Fit on validation predictions only. Add depth for the full model's hybrid."""
    def inputs(p, depth):
        z = logit(np.clip(p, 1e-7, 1 - 1e-7))
        return np.column_stack([z, -depth]) if depth is not None else z.astype(float)[:, None]

    train_x = inputs(validation, depth_validation)
    test_x = inputs(test, depth_test)
    for width, name in enumerate(('calibrated', 'hybrid')[:train_x.shape[1]], 1):
        model = LogisticRegression().fit(train_x[:, :width], y)
        yield name, model.predict_proba(test_x[:, :width])[:, 1]


def score_fold(cfg, fit, val, test):
    label = cfg.label_column
    y, yv = (d[label].to_numpy() for d in (fit, val))
    weight = (len(y)-y.sum())/y.sum()
    scores = {'prior': np.full(test.height, y.mean())}
    augmented = ['peer_depth', 'depth_change', 'flow_change']
    variants = {}
    for name, groups in [('book', ['book']), ('trade', ['trade']), ('full', ['book', 'trade'])]:
        variant = replace(cfg, feature_groups=groups + ['relative', 'clock'])
        cols = feature_columns(variant, fit.drop(augmented))
        cols = [c for c in cols if not (name == 'book' and c.startswith('reltrade_'))
                and not (name == 'trade' and c.startswith('relbook_'))]
        variants[name] = cols
    variants['peer'] = variants['full'] + augmented[:1]
    variants['local'] = variants['full'] + augmented[1:]
    depth = 'relbook_depth_vs_line'
    for name, cols in variants.items():
        model = make_model('xgboost', cfg.model.params, cfg.model.seed, pos_weight=weight)
        model.fit(fit.select(cols).to_numpy(), y)
        scores[name] = model.predict_proba(test.select(cols).to_numpy())[:, 1]
        vp = model.predict_proba(val.select(cols).to_numpy())[:, 1]
        depths = (val[depth].to_numpy(), test[depth].to_numpy()) if name == 'full' else ()
        for kind, p in calibrated_scores(vp, scores[name], yv, *depths):
            scores[kind if name == 'full' else f'{name}_{kind}'] = p
    p = scores['full'].astype(float)
    scores['unweighted'] = p / (p + weight * (1-p))
    return scores


def audit_fold(cfg, fit, val, test, events, scores=None):
    if scores is None:
        scores = score_fold(cfg, fit, val, test)
    yt = test[cfg.label_column].to_numpy()
    depth = 'relbook_depth_vs_line'
    report = {'log_depth_median_shift': test[depth].median() - fit[depth].median()}
    severe = events.filter(~pl.col('start_censored') & (pl.col('duration_s') >= 300))
    for name, p in scores.items():
        pred = test.select('asset', 'time').with_columns(pl.Series('prob', p))
        metrics = event_metrics(pred, severe, cfg.events.horizon_minutes, .5, 2, 60)
        loss = (yt-p)**2
        daily = pred.select('time', pl.Series('delta', loss - (yt-scores['full'])**2)).group_by(
            pl.col('time').dt.truncate('1d')).agg(pl.col('delta').sum(), pl.len().alias('n'))
        report[name] = {'ap': float(average_precision_score(yt, p)), 'brier': float(loss.mean()),
                        'long_events': metrics['n_events'], 'long_detected_at_half': metrics['events_detected'],
                        'brier_delta': block_bootstrap(daily, lambda d: d['delta'].sum()/d['n'].sum())
                        if daily.height > 1 else None}
    return report


def pooled(panel):
    names = panel.columns[3:]  # fold, time, target, then scores
    daily = panel.group_by('fold', pl.col('time').dt.date()).agg(
        pl.len(), *[(pl.col(s).cast(pl.Float64)-pl.col('target')).pow(2).sum().alias(s) for s in names]
    ).sort('fold', 'time')
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(daily['fold'].to_numpy() == f) for f in daily['fold'].unique().sort()]
    draws = np.column_stack([rng.choice(g, (5000, len(g))) for g in groups])
    n = daily['len'].to_numpy()[draws].sum(axis=1)
    report = {'rows': panel.height, 'prevalence': panel['target'].mean()}
    for s in names:
        delta = (daily[s]-daily['calibrated']).to_numpy()
        ci = np.percentile(delta[draws].sum(axis=1)/n, [2.5, 97.5])
        report[s] = {'ap': float(average_precision_score(panel['target'], panel[s])),
                     'mean': panel[s].mean(), 'brier': daily[s].sum()/panel.height,
                     'delta_vs_calibrated': float(delta.sum()/panel.height), 'ci95': ci.tolist(),
                     'folds_better': sum(bool(delta[g].sum() < 0) for g in groups)}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', help='Root containing features, labels and events')
    args = parser.parse_args()
    cfg = load_config('configs/v2_xgboost_both_rel.yaml')
    if args.data:
        cfg.data_root = args.data
    if xgboost.__version__ != '3.2.0':
        raise ValueError('Install xgboost==3.2.0 for the signal audit')
    if cfg.unlock_holdout or 'okx' not in cfg.holdout_venues:
        raise ValueError('Development venues only')
    assets = {f'{v}.{c}USDT' for v in ('binance', 'bybit') for c in ('BTC', 'ETH', 'SOL')}
    cfg.assets = [s for s in cfg.assets if s in assets]
    folds = make_folds(cfg.split.folds, cfg.events.horizon_minutes, cfg.split.embargo_minutes)
    if (len(folds) != 14 or max(f.test_end for f in folds).isoformat() != '2026-12-01T00:00:00+00:00'
            or any(a.test_end > b.test_start for a, b in zip(folds, folds[1:]))):
        raise ValueError('Expected 14 non-overlapping development folds through November 2026')
    df = load_dataset(cfg).filter(pl.col('time') < folds[-1].test_end)
    df = add_relative_features(add_clock_features(df), set(cfg.feature_groups))
    df = lagged_signals(df)
    events = load_events(cfg)
    if events is None:
        raise ValueError('Missing event tables')
    events = events.filter(pl.col('start') < folds[-1].test_end)
    if set(df['asset']) != assets or set(events['asset']) != assets or events.n_unique(['asset','start']) != events.height:
        raise ValueError('Incomplete development panel or duplicate event starts')
    gap = timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
    known = pl.col(cfg.label_column).is_not_null()
    coverage = df.select('time', known.alias('known'))
    df = df.filter(known & pl.col('relbook_depth_vs_line').is_finite())
    panels = []
    for fold in folds:
        train, test = split(df, fold)
        boundary = fold.train_cut - timedelta(days=cfg.validation_days)
        fit = train.filter(pl.col('time') <= boundary-gap)
        val = train.filter(pl.col('time') > boundary)
        counts = coverage.filter(fold.test_mask())
        info = {'fold': fold.number, 'joined': counts.height, 'known': counts['known'].sum(), 'rows': test.height}
        invalid = [name for name, data in [('fit', fit), ('calibration', val), ('test', test)]
                   if data[cfg.label_column].n_unique() != 2]
        if invalid:
            print(json.dumps({**info, 'skipped': 'empty or single class: ' + ', '.join(invalid)}), flush=True)
            continue
        scores = score_fold(cfg, fit, val, test)
        panels.append(test.select(pl.lit(fold.number).alias('fold'), 'time', pl.col(cfg.label_column).alias('target'),
                                  *[pl.Series(k, v) for k, v in scores.items()]))
        starts = events.filter(pl.col('start').is_between(fold.test_start, fold.test_end, closed='left'))
        report = audit_fold(cfg, fit, val, test, starts, scores)
        print(json.dumps({**info, **report}), flush=True)
    if not panels:
        raise ValueError('No usable development folds')
    panel = pl.concat(panels)
    off = ~horizon_touches_windows(panel['time'], cfg.events.horizon_minutes, cfg.scheduled_windows or DEFAULT_WINDOWS)
    print(json.dumps({'all': pooled(panel), 'off': pooled(panel.filter(pl.Series(off)))}))


if __name__ == '__main__':
    main()
