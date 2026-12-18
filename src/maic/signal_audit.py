"""Run from the repository root with python -m maic.signal_audit."""
import json
from dataclasses import replace
from datetime import timedelta

import numpy as np
import polars as pl
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from maic.config import load_config
from maic.evaluate.bootstrap import block_bootstrap
from maic.evaluate.metrics import event_metrics
from maic.experiment import (add_clock_features, add_relative_features, feature_columns,
                             load_dataset, load_events, make_folds, make_model, split)


def lagged_signals(df):
    keys = ['symbol', 'time']
    if df.select('venue', *keys).is_duplicated().any():
        raise ValueError('Duplicate venue minute')
    depth = pl.col('relbook_depth_vs_line')
    flow = pl.col('OFI_60s')
    lag = df.select('asset', pl.col('time') + pl.duration(minutes=1),
                    (depth.sum().over(keys) - depth.fill_null(0)).alias('peer_sum'),
                    (depth.count().over(keys).cast(pl.Int64) - depth.is_not_null().cast(pl.Int64)).alias('peers'),
                    depth.alias('past_depth'), flow.alias('past_flow'))
    return df.join(lag, on=['asset', 'time'], how='left', validate='1:1').with_columns(
        pl.when(pl.col('peers') > 0).then(pl.col('peer_sum') / pl.col('peers')).alias('peer_depth'),
        (depth - pl.col('past_depth')).alias('depth_change'),
        (flow - pl.col('past_flow')).alias('flow_change')).drop('past_depth', 'past_flow', 'peers', 'peer_sum')


def calibrated_scores(validation, test, y, depth_validation, depth_test):
    """Fit both mappings on held-out validation predictions only."""
    def inputs(p, depth):
        z = logit(np.clip(p, 1e-7, 1 - 1e-7))
        return np.column_stack([z, -depth])

    train_x = inputs(validation, depth_validation)
    test_x = inputs(test, depth_test)
    for width, name in enumerate(('calibrated', 'hybrid'), 1):
        model = LogisticRegression().fit(train_x[:, :width], y)
        yield name, model.predict_proba(test_x[:, :width])[:, 1]


def audit_fold(cfg, fit, val, test, events):
    label = cfg.label_column
    y, yv, yt = (d[label].to_numpy() for d in (fit, val, test))
    scores = {}
    augmented = ['peer_depth', 'depth_change', 'flow_change']
    for name, groups in [('book', ['book']), ('trade', ['trade']), ('full', ['book', 'trade'])]:
        variant = replace(cfg, feature_groups=groups + ['relative', 'clock'])
        cols = feature_columns(variant, fit.drop(augmented))
        cols = [c for c in cols if not (name == 'book' and c.startswith('reltrade_'))
                and not (name == 'trade' and c.startswith('relbook_'))]
        model = make_model('xgboost', cfg.model.params, cfg.model.seed, pos_weight=(len(y)-y.sum())/y.sum())
        model.fit(fit.select(cols).to_numpy(), y)
        scores[name] = model.predict_proba(test.select(cols).to_numpy())[:, 1]
        if name == 'full':
            vp = model.predict_proba(val.select(cols).to_numpy())[:, 1]
            depth = 'relbook_depth_vs_line'
            scores.update(calibrated_scores(vp, scores[name], yv, val[depth].to_numpy(), test[depth].to_numpy()))
    for name, extra in [('peer', augmented[:1]), ('local', augmented[1:])]:
        model.fit(fit.select(cols + extra).to_numpy(), y)
        scores[name] = model.predict_proba(test.select(cols + extra).to_numpy())[:, 1]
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


def main():
    cfg = load_config('configs/v2_xgboost_both_rel.yaml')
    if cfg.unlock_holdout:
        raise ValueError('Development venues only')
    df = add_relative_features(add_clock_features(load_dataset(cfg)), set(cfg.feature_groups))
    df = lagged_signals(df)
    events = load_events(cfg)
    if events is None:
        raise ValueError('Missing event tables')
    gap = timedelta(minutes=cfg.events.horizon_minutes + cfg.split.embargo_minutes)
    df = df.filter(pl.col(cfg.label_column).is_not_null() & pl.col('relbook_depth_vs_line').is_finite())
    for fold in make_folds(cfg.split.folds, cfg.events.horizon_minutes, cfg.split.embargo_minutes):
        train, test = split(df, fold)
        boundary = fold.train_cut - timedelta(days=cfg.validation_days)
        fit = train.filter(pl.col('time') <= boundary-gap)
        val = train.filter(pl.col('time') > boundary)
        if any(d[cfg.label_column].n_unique() != 2 for d in (fit, val, test)):
            print(json.dumps({'fold': fold.number, 'skipped': 'empty or single class'}))
            continue
        print(json.dumps({'fold': fold.number, 'rows': test.height, **audit_fold(cfg, fit, val, test, events)}))


if __name__ == '__main__':
    main()
