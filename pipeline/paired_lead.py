"""Replay saved development scores. Run: python pipeline/paired_lead.py --results results --out results/paired

These scores exclude rows with missing targets. Even past-only cuts here describe
the retained sample, not an operational stream. See PAIRED_LEAD_DESIGN.md.
"""
import argparse
import hashlib
import runpy
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from maic.calendar import DEFAULT_WINDOWS, scheduled_events
from maic.config import load_config
from maic.evaluate.metrics import event_metrics_fast, warnings_table
from maic.splits import make_folds

budget_warn = runpy.run_path(str(ROOT / 'pipeline/05_report.py'))['budget_warn']
XGB, RULE = 'v2_xgboost_both_rel', 'depth_vs_threshold'
KEY = ['asset', 'time']
DAY = timedelta(days=1)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            digest.update(chunk)
    print(digest.hexdigest(), path)


def load_panel(root, folds, assets):
    panels = []
    for fold in folds:
        parts = []
        for run, score in [('v2_baselines', RULE), (XGB, 'model')]:
            path = root / run / f'fold_{fold.number}' / 'scores.parquet'
            if not path.is_file():
                raise FileNotFoundError(f'Missing development scores: {path}')
            fingerprint(path)
            df = pl.read_parquet(path, columns=KEY + ['fold', 'unscheduled', 'y_true', score])
            if df.schema['time'].time_zone is None:
                df = df.with_columns(pl.col('time').dt.replace_time_zone('UTC'))
            valid = (fold.test_mask() & (pl.col('fold') == fold.number) & pl.col('asset').is_in(assets)
                     & pl.col('y_true').is_in([0, 1]) & pl.col('unscheduled').is_not_null())
            if not df.height or not df.select(valid.fill_null(False).all()).item() or df.n_unique(KEY) != df.height:
                raise ValueError(f'Invalid or duplicate development rows in {path}')
            parts.append(df.with_columns(pl.when(pl.col(score).is_finite()).then(pl.col(score).cast(pl.Float64)).alias(score),
                                         pl.col('time').dt.convert_time_zone('UTC').dt.cast_time_unit('us')))
        base, model = parts
        both = base.join(model, on=KEY, how='full', coalesce=True, suffix='_x')
        print(fold.number, both.group_by('asset').agg(pl.col('fold', 'fold_x', RULE, 'model').null_count()).to_dicts())
        if both.filter((pl.col('unscheduled') != pl.col('unscheduled_x')) | (pl.col('y_true') != pl.col('y_true_x'))).height:
            raise ValueError(f'Conflicting labels or schedule in fold {fold.number}')
        panels.append(both.filter(pl.col('fold').is_not_null()).select(*base.columns, pl.col('model').alias(XGB)))
    return pl.concat(panels, how='vertical_relaxed').sort(KEY)


def leads(events, pred):
    """A null lead denotes a miss. Equality at the left boundary counts."""
    fires = warnings_table(pred, .5, 2, 60).select('asset', 'fire_time')
    matched = (events.with_columns((pl.col('start') - pl.duration(minutes=30)).alias('lo'))
               .sort('asset', 'lo').join_asof(fires, by='asset', left_on='lo', right_on='fire_time',
                                              strategy='forward', check_sortedness=False))
    return matched.select(pl.when(pl.col('fire_time') < pl.col('start'))
                          .then((pl.col('start') - pl.col('fire_time')).dt.total_minutes()).alias('lead'))['lead']


def counts(paired):
    x, r = (paired[s].fill_null(0).to_numpy() for s in (XGB, RULE))
    delta = (x - r)[(x > 0) & (r > 0)]
    out = dict(events=len(x), earlier=int(sum(delta > 0)), tied=int(sum(delta == 0)), later=int(sum(delta < 0)),
               median_delta=float(np.median(delta)) if len(delta) else None)
    for k in (1, 5, 10, 15, 20, 25):
        a, b = x >= k, r >= k
        for name, mask in [('both', a & b), ('x_only', a & ~b), ('rule_only', ~a & b), ('neither', ~a & ~b)]:
            out[f'{name}_{k}m'] = int(mask.sum())
        out[f'recall_delta_{k}m'] = float(a.mean() - b.mean()) if len(x) else None
    return out


def benchmark(panel, events, reference):
    rows = []
    for subset in ('all', 'unscheduled'):
        d = panel if subset == 'all' else panel.filter('unscheduled')
        e = events if subset == 'all' else events.filter(~pl.col('scheduled'))
        span = d.group_by('asset').agg(pl.col('time').min().alias('first'), pl.col('time').max().alias('last'))
        eligible = (e.join(span, on='asset').filter((pl.col('start') >= pl.col('first') + pl.duration(minutes=30))
                                                   & (pl.col('start') <= pl.col('last'))).sort('asset', 'start'))
        for pct in (1, 2, 5):
            pair = eligible
            for s in (XGB, RULE):
                pred = d.select(KEY).with_columns(budget_warn(d, s, pct).alias('prob'))
                m = event_metrics_fast(pred, e, 30, .5, 2, 60)
                expected = reference.filter((pl.col('group') == 'all series') & (pl.col('subset') == subset)
                                            & (pl.col('scorer') == s) & (pl.col('budget_pct') == pct))
                if expected.height != 1:
                    raise ValueError(f'Missing or duplicate benchmark: {subset} {s} {pct}')
                for key, digits in [('event_recall', 3), ('lead_median_min', 1), ('false_alarms_per_day', 2),
                                    ('pct_time_in_warning', 2), ('warning_precision', 3)]:
                    col = 'false_alarms_per_series_day' if key == 'false_alarms_per_day' else key
                    if round(float(m[key]), digits) != expected[col][0]:
                        raise ValueError(f'{subset} {s} {pct}% {key}: {m[key]} vs {expected[col][0]}')
                lead = leads(eligible, pred)
                if len(lead) != m['n_events'] or lead.count() != m['events_detected'] or lead.median() != m['lead_median_min']:
                    raise ValueError(f'Pairing disagrees with MAIC: {subset} {s} {pct}')
                pair = pair.with_columns(lead.alias(s))
            rows.append(dict(subset=subset, budget=pct, **counts(pair)))
    return rows


def rolling_cuts(d, start, end, n_assets):
    common = d.filter(pl.col(XGB).is_finite() & pl.col(RULE).is_finite()).sort('time')
    times = common['time'].dt.epoch('s').to_numpy()
    rows = []
    day = start + 7 * DAY
    while day < end:
        lo, hi = np.searchsorted(times, [(day - 7 * DAY).timestamp(), day.timestamp()])
        if hi - lo >= .8 * n_assets * 7 * 1440:
            hist = common.slice(int(lo), int(hi - lo))
            cuts = {s: np.quantile(hist[s].to_numpy(), [.99, .98, .95], method='inverted_cdf') for s in (XGB, RULE)}
            for i, pct in enumerate((1, 2, 5)):
                rows.append(dict(day=day.date(), budget=pct, x_cut=cuts[XGB][i], r_cut=cuts[RULE][i]))
        else:
            print(f'Excluded {day.date()}: {hi-lo} paired calibration minutes')
        day += DAY
    return rows


def conditional(panel, events, folds, n_assets):
    for fold in folds:
        d = panel.filter(pl.col('fold') == fold.number).with_columns(pl.col('time').dt.date().alias('day'))
        cuts = rolling_cuts(d, fold.test_start, fold.test_end, n_assets)
        if not cuts:
            continue
        coverage = (d.filter(pl.col(XGB).is_finite() & pl.col(RULE).is_finite())
                    .with_columns(pl.col('time').shift(30).over('asset').alias('old'))
                    .filter(pl.col('time') - pl.col('old') == pl.duration(minutes=30))
                    .select('asset', (pl.col('time') + pl.duration(minutes=1)).alias('start'), pl.lit(True).alias('complete')))
        for pct in (1, 2, 5):
            days = pl.DataFrame(cuts).filter(pl.col('budget') == pct).sort('day')
            # A missing calibration day starts a new run. Keep zero-event days.
            days = days.with_columns((pl.col('day').diff() != pl.duration(days=1)).fill_null(True).cum_sum().alias('run'))
            days = days.with_columns(pl.col('day').min().over('run').alias('since'))
            e = (events.with_columns(pl.col('start').dt.date().alias('day')).join(days, on='day')
                 .join(coverage, on=['asset', 'start'], how='left')
                 .filter(pl.col('start').dt.epoch('s') >= pl.col('since').cast(pl.Int64)*86400 + 31*60)
                 .sort('asset', 'start'))
            ranked = d.with_columns(*[budget_warn(d, s, pct).alias(s+'_rank') for s in (XGB, RULE)])
            sample = ranked.join(days, on='day').sort(KEY)
            for policy in ('rank', 'rolling'):
                pair = e
                daily = days.select('day').with_columns(pl.lit(fold.number).alias('fold'))
                for s, cut, tag in [(XGB, 'x_cut', 'x'), (RULE, 'r_cut', 'rule')]:
                    flag = pl.col(s+'_rank') if policy == 'rank' else (pl.col(s) > pl.col(cut)).fill_null(False)
                    pred = sample.with_columns(flag.cast(pl.Float64).alias('prob'))
                    pair = pair.with_columns(leads(e, pred).alias(s))
                    fires = warnings_table(pred, .5, 2, 60).select('asset', pl.col('fire_time').alias('time'), pl.lit(1).alias('fire'))
                    stats = pred.join(fires, on=KEY, how='left').group_by('day').agg(
                        pl.len().alias(tag+'_n'), pl.col('prob').sum().alias(tag+'_flags'),
                        pl.col('fire').sum().alias(tag+'_fires'),
                        pl.col('fire').filter(pl.col('y_true') == 0).sum().alias(tag+'_false'),
                        pl.col(s).count().alias(tag+'_finite'), (pl.col(s) == pl.col(cut)).sum().alias(tag+'_rolling_cut_ties'))
                    daily = daily.join(stats, on='day', how='left').fill_null(0)
                yield (policy, pct), (pair, daily)


def intervals(pair, daily, block, draws=10000):
    """Resample days jointly. Integer lead histograms preserve the paired median."""
    daily = daily.sort('fold', 'day')
    dates = daily['day'].to_list()
    lookup = {day: i for i, day in enumerate(dates)}
    hist = np.zeros((len(dates), 59), dtype=np.int64)
    stats = np.zeros((len(dates), 4), dtype=np.int64)
    stats[:, 2] = (daily['x_false'].cast(pl.Int64) - daily['rule_false']).to_numpy()
    stats[:, 3] = daily['x_n'].to_numpy()
    for day, x, r in pair.select('day', XGB, RULE).iter_rows():
        i = lookup[day]
        stats[i, 0] += int((x or 0) >= 10) - int((r or 0) >= 10)
        stats[i, 1] += 1
        if x and r:
            hist[i, x - r + 29] += 1
    rng = np.random.default_rng(42)
    weights = np.zeros((draws, len(dates)), dtype=np.int16)
    for fold in daily['fold'].unique().sort():
        idx = np.flatnonzero(daily['fold'].to_numpy() == fold)
        n = len(idx)
        starts = rng.integers(n, size=(draws, (n + block - 1)//block))
        take = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        np.add.at(weights, (np.arange(draws)[:, None], idx[take]), 1)
    cumulative = (weights @ hist).cumsum(axis=1)
    size = cumulative[:, -1:]
    lower = (cumulative > (size-1)//2).argmax(axis=1)
    upper = (cumulative > size//2).argmax(axis=1)
    med = np.where(size[:, 0] > 0, (lower + upper)/2 - 29, np.nan)
    hits, total, false, exposure = (weights @ stats).T
    with np.errstate(invalid='ignore', divide='ignore'):
        values = dict(median_delta=med, recall_delta_10m=hits/total, false_delta=1440*false/exposure)
    result = {}
    for key, arr in values.items():
        valid = arr[np.isfinite(arr)]
        result[key+'_undefined'] = draws - len(valid)
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) >= .95*draws else (None, None)
        result[key+'_lo'], result[key+'_hi'] = lo, hi
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(str(ROOT/'configs/v2_base.yaml'))
    replay(cfg, args.results, args.out)


def replay(cfg, results, out):
    assets = [a for a in cfg.assets if a.startswith(('binance.', 'bybit.'))]
    folds = make_folds(cfg.split.folds, 30, 60)
    panel = load_panel(results, folds, assets)
    for path in ('configs/v2_base.yaml', 'docs/labels/clean_events.csv', 'docs/results/report/budget.csv'):
        fingerprint(ROOT/path)
    events = pl.read_csv(ROOT/'docs/labels/clean_events.csv', try_parse_dates=True).filter(pl.col('asset').is_in(assets))
    if events.n_unique(['asset', 'start']) != events.height:
        raise ValueError('Duplicate event starts')
    events = events.with_columns(pl.Series('scheduled', scheduled_events(events, cfg.scheduled_windows or DEFAULT_WINDOWS)))
    original = benchmark(panel, events, pl.read_csv(ROOT/'docs/results/report/budget.csv'))
    out.mkdir(parents=True, exist_ok=False)
    pl.DataFrame(original).write_csv(out/'matched_benchmark.csv')
    groups = {}
    for key, data in conditional(panel, events, folds, len(assets)):
        groups.setdefault(key, []).append(data)
    if not groups:
        raise ValueError('No eligible calibration days')
    rows = []
    for (policy, pct), parts in groups.items():
        pair, daily = [pl.concat(frames) for frames in zip(*parts)]
        daily.write_csv(out/f'conditional_{policy}_{pct}_days.csv')
        totals = daily.drop('day', 'fold').sum().row(0, named=True)
        if not totals['x_n']:
            raise ValueError('No test rows on eligible days')
        for tag in ('x', 'rule'):
            flags = totals[tag+'_flags']
            totals[tag+'_pct'] = 100 * flags / totals[tag+'_n']
            finite = totals[tag+'_finite']
            totals[tag+'_finite_pct'] = 100 * flags / finite if finite else None
            totals[tag+'_false_per_day'] = 1440 * totals[tag+'_false'] / totals[tag+'_n']
        for block in (1, 3):
            rows.append(dict(policy=policy, budget=pct, block=block, subset='all', **counts(pair), **totals,
                             **intervals(pair, daily, block)))
        for name, expr in [('unscheduled', ~pl.col('scheduled')), ('long', pl.col('duration_s') >= 300),
                           ('complete', pl.col('complete')), ('binance', pl.col('asset').str.starts_with('binance.')),
                           ('bybit', pl.col('asset').str.starts_with('bybit.'))]:
            rows.append(dict(policy=policy, budget=pct, subset=name, **counts(pair.filter(expr))))
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out/'conditional.csv')
    return panel, events, folds, groups


if __name__ == '__main__':
    main()
