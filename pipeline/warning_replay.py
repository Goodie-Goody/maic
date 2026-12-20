"""Run from the repository root with python -m pipeline.warning_replay."""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from pipeline import paired_lead as b
from maic import experiment as exp
from maic.calendar import horizon_touches_windows


def budget_flags(scores, count, rng):
    cut = np.partition(scores, -count)[-count]
    flags = scores > cut
    ties = np.flatnonzero(scores == cut)
    flags[rng.choice(ties, count - flags.sum(), replace=False)] = True
    return flags


def allocation_cut(rank, negative, target):
    """First rank at which false fires reach target. Rows are series, columns minutes."""
    # At minute t a fire exists from max(r[t-1], r[t]) until r[t-2] enters.
    # Counts can fall as adjacent runs merge. Sweep all changes at a tie together.
    enter = np.maximum(rank[:, :-1], rank[:, 1:])
    leave = np.pad(rank[:, :-2], ((0, 0), (1, 0)), constant_values=np.inf)
    use = negative[:, 1:] & (enter < leave) & np.isfinite(enter)
    candidates = np.unique(enter[use])
    counts = (np.searchsorted(np.sort(enter[use]), candidates, side='right')
              - np.searchsorted(np.sort(leave[use]), candidates, side='right'))
    reached = np.flatnonzero(counts >= target)
    if not reached.size:
        raise ValueError('False-alarm target unreachable')
    return candidates[reached[0]]


def evaluate(rows, events, flag):
    pred = rows.with_columns(pl.Series('prob', flag.astype(float)))
    fires = b.warnings_table(pred, .5, 2, 60).select('asset', pl.col('fire_time').alias('time'))
    false = fires.join(rows, on=b.KEY, validate='1:1').filter(pl.col('y_true') == 0)
    return b.leads(events, pred).fill_null(0).to_numpy() >= 10, false['time'].dt.epoch('d').to_numpy()


def allocation(rows, events, fold, assets):
    i = rows['asset'].replace_strict(dict(zip(assets, range(len(assets))))).to_numpy()
    t = rows['time'].dt.epoch('s').to_numpy() // 60 - int(fold.test_start.timestamp()) // 60
    rank = np.full((len(assets), (fold.test_end - fold.test_start).days * 1440), np.inf)
    negative = np.zeros_like(rank, bool)
    negative[i, t] = rows['y_true'].to_numpy() == 0
    scores = rows[b.XGB].to_numpy()
    off = rows['unscheduled'].to_numpy()
    inside = events['scheduled'].to_numpy()
    g = rankdata(-scores, method='max') / len(scores)
    h = g.copy()
    for mask in (off, ~off):
        h[mask] = rankdata(-scores[mask], method='max') / mask.sum()
    for w in np.linspace(0, 1, 21):
        rank[i, t] = (1-w)*g + w*h
        target = int(np.ceil(len(rows) * 1.5 / 1440))
        cut = allocation_cut(rank, negative, target)
        hit, false = evaluate(rows, events, rank[i, t] <= cut)
        if len(false) != target:
            raise ValueError(f'Fold {fold.number}, weight {w}: expected {target} false fires, got {len(false)}')
        yield (hit & inside).sum(), (hit & ~inside).sum(), len(false)


def refit(cfg, data, fold, meta, archive):
    train, test = exp.split(data, fold)
    boundary = fold.train_cut - timedelta(days=cfg.validation_days)
    labelled = train.drop_nulls('target')
    fit = labelled.filter(pl.col('time') <= boundary - timedelta(minutes=90))
    val = labelled.filter(pl.col('time') > boundary)
    y = fit['target'].to_numpy()
    info = meta['folds'][fold.number-1]
    if len(fit) != info['inner_train_rows'] or info['fold'] != fold.number:
        raise ValueError('Training sample differs from archive')
    windows = cfg.scheduled_windows or b.DEFAULT_WINDOWS
    stream = test.select('asset', pl.col('time').dt.cast_time_unit('us'), 'target',
                         pl.col('relbook_depth_vs_line').is_finite().fill_null(False).alias('avail'))
    stream = stream.with_columns(pl.Series('off', ~horizon_touches_windows(test['time'], 30, windows)))
    cols = meta['features']
    clock = [s for s in cols if s.startswith('clock_')]
    for name, features in [('full', cols), ('calendar', clock), ('market', [s for s in cols if s not in clock])]:
        def matrix(frame):
            x = frame.select(features).to_numpy().astype(float)
            x[~np.isfinite(x)] = np.nan
            return x

        model = exp.make_model('xgboost', cfg.model.params, cfg.model.seed,
                               pos_weight=float((len(y)-y.sum())/y.sum()))
        model.fit(matrix(fit), y)
        if name == 'full':
            cut = exp.fit_cut(model.predict_proba(matrix(val))[:, 1], val['target'].to_numpy())
            if cut != info['scores']['model']['cut']:
                raise ValueError(f'Validation cut mismatch in fold {fold.number}: {cut}')
        stream = stream.with_columns(pl.Series(name, model.predict_proba(matrix(test))[:, 1]))
    known = stream.drop_nulls('target')
    if not known.select(*b.KEY, pl.col('target').alias('y_true'), pl.col('off').alias('unscheduled')).equals(
            archive.select(*b.KEY, 'y_true', 'unscheduled')):
        raise ValueError('Test keys, labels or schedule differ from archive')
    diff = abs(known['full'] - archive[b.XGB])
    if diff.null_count() or not diff.is_finite().all() or diff.max() > 8e-6:
        raise ValueError(f'Score mismatch in fold {fold.number}: {diff.max()}')
    return stream, archive.hstack(known.select('full', 'calendar', 'market')), diff.max()


def dispatch(base, extra, off, y, valid, delay=90):
    keep = base.copy()
    for i, row in enumerate(base):
        last = -100
        for t in np.flatnonzero(row):
            if not off[i, t] and t-last <= 5:
                keep[i, t] = False
            else:
                last = t
    earned = np.sort(np.where(base & ~keep & (y == 0))[1])
    eligible = valid & off & ~base
    for lag in range(1, 6):
        eligible[:, lag:] &= ~keep[:, :-lag]
    sent = keep.copy()
    spent = 0
    for t, i in zip(*np.where((extra & eligible).T)):
        if spent == len(earned) or earned[spent] + delay >= t//1440*1440:
            continue
        if not sent[i, max(0, t-5):t].any():
            sent[i, t] = True
            spent += 1
    return keep, sent, eligible


def placebo(keep, sent, eligible, rng):
    random = keep.copy()
    for u in range(0, keep.shape[1]-1439, 1440):
        day = slice(u, u+1440)
        need = (sent[:, day] & ~keep[:, day]).sum()
        if not need:
            continue
        for ix in rng.permutation(np.flatnonzero(eligible[:, day])):
            i, minute = divmod(ix, 1440)
            t = u + minute
            near = slice(max(0, t-5), t+6)
            if (random[i, near] & ~keep[i, near]).any():
                continue
            random[i, t] = True
            need -= 1
            if not need:
                break
        if need:
            raise ValueError('Cannot match daily addition count')
    return random


def stream_replay(stream, events, fold, assets, random_hits):
    start = int(fold.test_start.timestamp()) // 60
    n = len(stream)//len(assets)
    if stream['asset'].unique().sort().to_list() != assets or not np.array_equal(
            stream['time'].dt.epoch('s').to_numpy(), np.tile((start+np.arange(n))*60, len(assets))):
        raise ValueError('Expected a complete minute grid per series')
    stream = stream.with_columns(pl.col('target').cast(pl.Int8).fill_null(-1))
    x, m, avail, off, y = [stream[s].to_numpy().reshape(len(assets), n)
                           for s in ('full', 'market', 'avail', 'off', 'target')]
    valid = np.zeros(n, bool)
    flags = np.zeros((3, len(assets), n), bool)
    for u in range(10080, n-1439, 1440):
        hist, day = slice(u-10080, u), slice(u, u+1440)
        ok = avail[:, hist]
        if ok.sum() < 48384:
            continue
        valid[day] = True
        for j, (score, pct, mask) in enumerate([(x, .99, ok), (m, .9985, ok & off[:, hist]), ((x+m)/2, .99, ok)]):
            cut = np.quantile(score[:, hist][mask], pct, method='inverted_cdf')
            flags[j, :, day] = score[:, day] > cut
    if not valid.any():
        return
    fires = np.zeros_like(flags)
    fires[:, :, 1:] = flags[:, :, 1:] & flags[:, :, :-1]
    fires[:, :, 2:] &= ~flags[:, :, :-2]
    base, extra, mean = fires
    keep, sent, eligible = dispatch(base, extra, off, y, valid)
    slow = dispatch(base, extra, off, y, valid, 1440)[1]
    starts = events['start'].dt.epoch('s').to_numpy()//60 - start
    use = np.array([31 <= t < n and valid[t-31:t+1].all() for t in starts])
    times = starts[use]
    subset = events.filter(pl.Series(use))
    inside = subset['scheduled'].to_numpy()
    series = subset['asset'].replace_strict(dict(zip(assets, range(len(assets))))).to_numpy()

    def hits(alerts):
        return alerts[series[:, None], times[:, None]-np.arange(10, 31)].any(axis=1)

    for seed in range(len(random_hits)):
        rng = np.random.default_rng(seed + fold.number*10000)
        random_hits[seed] += (hits(placebo(keep, sent, eligible, rng)) & ~inside).sum()
    original = hits(base)
    for name, arm in [('full', base), ('suppress', keep), ('reuse', sent), ('24h', slow), ('mean', mean)]:
        hit = hits(arm)
        for u in np.flatnonzero(valid[::1440])*1440:
            day = (times//1440 == u//1440)
            sl = slice(u, u+1440)
            alerts = arm[:, sl]
            yield dict(fold=fold.number, day=(start+u)//1440, policy=name, inside=(day & inside).sum(),
                       outside=(day & ~inside).sum(), scheduled=(day & inside & hit).sum(),
                       off=(day & ~inside & hit).sum(), retained=(day & inside & hit & original).sum(),
                       shared_off=(day & ~inside & hit & original).sum(), sent=alerts.sum(),
                       false=(alerts & (y[:, sl] == 0)).sum(), unknown=(alerts & (y[:, sl] < 0)).sum())


def ablation(rows, events, daily, fold):
    rng = np.random.default_rng(42 + 10000*fold.number)
    days = daily['day'].cast(pl.Int32).to_numpy()
    onset = events['start'].dt.epoch('d').to_numpy()
    inside = events['scheduled'].to_numpy()
    dates = rows['time'].dt.epoch('d').to_numpy()
    for name in ('full', 'calendar', 'market'):
        flag = budget_flags(rows[name].to_numpy(), round(.01*len(rows)), rng)
        hit, false = evaluate(rows, events, flag)
        for day in days:
            mask = onset == day
            yield dict(fold=fold.number, day=day, policy=name, inside=(mask & inside).sum(),
                       outside=(mask & ~inside).sum(), scheduled=(mask & inside & hit).sum(),
                       off=(mask & ~inside & hit).sum(), n=(dates == day).sum(),
                       flags=flag[dates == day].sum(), false=(false == day).sum())


def summarize(records, comparisons, path):
    d = pl.DataFrame(records).sort('fold', 'day')
    totals = d.drop('fold', 'day').group_by('policy', maintain_order=True).sum()
    if 'n' in totals.columns:
        totals = totals.with_columns((1440*pl.col('false')/pl.col('n')).alias('false_per_series_day'))
    totals.write_csv(path)
    for left, right, metric in comparisons:
        a, r = [d.filter(pl.col('policy') == p) for p in (left, right)]
        if not a.select('fold','day','inside','outside').equals(r.select('fold','day','inside','outside')):
            raise ValueError('Unpaired days')
        diff = (a[metric]-r[metric]).to_numpy()
        den = a['inside' if metric == 'scheduled' else 'outside'].to_numpy()
        rng = np.random.default_rng(42)
        groups = [np.flatnonzero(a['fold'].to_numpy() == f) for f in sorted(a['fold'].unique())]
        ix = np.column_stack([rng.choice(g, (10000, len(g))) for g in groups])
        lo, hi = np.percentile(100*diff[ix].sum(1)/den[ix].sum(1), [2.5, 97.5])
        yield dict(left=left, right=right, metric=metric, days=len(a), pp=100*diff.sum()/den.sum(), lo=lo, hi=hi)


def main():
    import xgboost
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'results', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    cfg = b.load_config(str(b.ROOT/'configs/v2_xgboost_both_rel.yaml'))
    assets = sorted(a for a in cfg.assets if a.startswith(('binance.', 'bybit.')))
    expected = [f'{venue}.{coin}USDT' for venue in ('binance', 'bybit') for coin in ('BTC', 'ETH', 'SOL')]
    if cfg.unlock_holdout or 'okx' not in cfg.holdout_venues or assets != expected:
        raise ValueError('Expected six development series with OKX locked')
    cfg.assets, cfg.data_root = assets, str(args.data)
    if xgboost.__version__ != '3.2.0' or cfg.model.seed != 42:
        raise ValueError('Expected XGBoost 3.2.0 and seed 42')
    folds = b.make_folds(cfg.split.folds, 30, 60)
    if len(folds) != 14 or any(f.test_end.isoformat()[:10] > '2026-12-01' for f in folds):
        raise ValueError('Expected development folds ending before December 2026')
    out = args.out
    panel, events, folds, groups = b.replay(cfg, args.results, out)
    parts = groups['rolling', 1]
    pairs, days = [pl.concat(x) for x in zip(*parts)]
    delta = (pairs[b.XGB]-pairs[b.RULE]).drop_nulls().to_numpy().astype(int)
    pl.DataFrame({'minutes': np.arange(-29,30), 'events': np.bincount(delta+29, minlength=59)}).write_csv(out/'warning_pairs.csv')
    schedule = []
    schedule_ci = []
    for inside in (True, False):
        q = pairs.filter(pl.col('scheduled') == inside)
        ci = b.intervals(q, days, 1)
        schedule_ci.append(dict(scheduled=int(inside), pp=100*((q[b.XGB].fill_null(0)>=10).mean()-
                                                              (q[b.RULE].fill_null(0)>=10).mean()),
                                lo=100*ci['recall_delta_10m_lo'], hi=100*ci['recall_delta_10m_hi']))
        schedule.append(dict(scheduled=int(inside), events=len(q), xgb=(q[b.XGB]>=10).sum(), rule=(q[b.RULE]>=10).sum()))
    pl.DataFrame(schedule_ci).write_csv(out/'schedule_differences.csv')
    pl.DataFrame(schedule).write_csv(out/'warning_schedule.csv')
    meta = json.loads((args.results/b.XGB/'metrics.json').read_text())
    data = exp.load_dataset(cfg, exp.needed_columns(cfg)).filter(pl.col('time') < folds[-1].test_end)
    data = exp.add_relative_features(exp.add_clock_features(data), set(cfg.feature_groups))
    if set(meta['features']) != set(exp.feature_columns(cfg, data)) or len(meta['features']) != 59:
        raise ValueError('Feature mismatch')
    grid = np.zeros((21, 3), int)
    random_hits = np.zeros(100, int)
    matched, alerts, parity = [], [], []
    for fold in folds:
        archive = panel.filter(pl.col('fold') == fold.number).sort(b.KEY)
        stream, known, error = refit(cfg, data, fold, meta, archive)
        parity.append(dict(fold=fold.number, n=len(archive), max_error=error))
        print('Fold', fold.number, 'maximum score error', error, flush=True)
        alerts.extend(stream_replay(stream, events, fold, assets, random_hits))
        daily = days.filter(pl.col('fold') == fold.number).sort('day')
        if daily.is_empty():
            continue
        dates = daily['day'].to_list()
        rows = known.filter(pl.col('time').dt.date().is_in(dates) & pl.col(b.RULE).is_finite())
        starts = pairs.filter(pl.col('day').is_in(dates)).sort('asset','start')
        matched.extend(ablation(rows, starts, daily, fold))
        grid += np.array(list(allocation(rows, starts, fold, assets)))
    pl.DataFrame(parity).write_csv(out/'parity.csv')
    np.savetxt(out/'warning_tradeoff.csv', np.c_[np.linspace(0,1,21), grid], delimiter=',',
               fmt=['%.2f','%d','%d','%d'], header='weight,inside,outside,false', comments='')
    intervals = list(summarize(matched, [('full','calendar','scheduled'), ('market','full','off')], out/'ablation.csv'))
    intervals.extend(summarize(alerts, [('reuse','full','off')], out/'dispatch.csv'))
    pl.DataFrame(intervals).write_csv(out/'differences.csv')
    observed = sum(row['off'] for row in alerts if row['policy']=='reuse')
    pl.DataFrame({'seed': np.arange(100), 'off': random_hits, 'matched_or_beat': random_hits>=observed}).write_csv(out/'placebo.csv')


if __name__ == '__main__':
    main()
