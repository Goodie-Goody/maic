from datetime import datetime, timedelta, timezone

import polars as pl
import pytest

from pipeline.paired_lead import (DAY, RULE, XGB, benchmark, budget_warn, conditional, counts,
                                  intervals, leads, load_panel, rolling_cuts)
from maic.evaluate.metrics import event_metrics_reference
from maic.splits import Fold

T = datetime(2025, 10, 1, tzinfo=timezone.utc)
FOLD = Fold(1, T-60*DAY, T-DAY, T, T+9*DAY)


def minute(i):
    return T + timedelta(minutes=i)


def test_shared_event_and_reproduction_gate():
    d = pl.DataFrame({'asset': ['A']*400, 'time': [minute(i) for i in range(400)], 'fold': 1,
                      'unscheduled': True, XGB: [float(i in (39, 40, 84, 85)) for i in range(400)],
                      RULE: [float(i in (39, 40, 167, 168)) for i in range(400)]})
    e = pl.DataFrame({'asset': ['A']*3, 'start': [minute(i) for i in (50, 110, 170)], 'scheduled': False})
    reference = []
    for s in (XGB, RULE):
        for pct in (1, 2, 5):
            pred = d.with_columns(budget_warn(d, s, pct).alias('prob'))
            m = event_metrics_reference(pred, e, 30, .5, 2, 60)
            if pct == 1:
                assert m['lead_median_min'] == (17.5 if s == XGB else 6)
            for sub in ('all', 'unscheduled'):
                reference.append(dict(group='all series', subset=sub, scorer=s, budget_pct=pct,
                                      lead_median_min=m['lead_median_min'], event_recall=round(m['event_recall'], 3),
                                      pct_time_in_warning=round(m['pct_time_in_warning'], 2),
                                      warning_precision=round(m['warning_precision'], 3),
                                      false_alarms_per_series_day=round(m['false_alarms_per_day'], 2)))
    result = benchmark(d, e, pl.DataFrame(reference))[0]
    assert result['median_delta'] == 0 and result['tied'] == 1
    assert result['both_1m'] == result['x_only_1m'] == result['rule_only_1m'] == 1
    reference[0]['event_recall'] = 0.
    with pytest.raises(ValueError, match='event_recall'):
        benchmark(d, e, pl.DataFrame(reference))


def test_lead_boundaries_gap_and_midnight():
    p = pl.DataFrame({'asset': ['A']*6, 'time': [minute(i) for i in (9, 10, 60, 62, 1439, 1440)], 'prob': 1.})
    e = pl.DataFrame({'asset': ['A']*5, 'start': [minute(i) for i in (10, 40, 41, 70, 1441)]})
    assert leads(e, p).to_list() == [None, 30, None, None, 1]


def test_saved_replay(tmp_path):
    n = 9*1440
    d = pl.DataFrame({'asset': ['A']*n, 'time': [minute(i) for i in range(n)], 'fold': 1,
                      'unscheduled': True, 'y_true': 0, RULE: [0.]*n,
                      'model': [float(i in (7*1440+39, 7*1440+40)) for i in range(n)]})
    for run, drop in [('v2_baselines', 'model'), (XGB, RULE)]:
        path = tmp_path/run/'fold_1'/'scores.parquet'
        path.parent.mkdir(parents=True)
        d.drop(drop).write_parquet(path)
    panel = load_panel(tmp_path, [FOLD], ['A'])
    e = pl.DataFrame({'asset': ['A'], 'start': [minute(7*1440+50)]})
    changed = panel.with_columns(pl.when(pl.col('time') >= T+7*DAY).then(9.).otherwise(pl.col(XGB)).alias(XGB))
    assert rolling_cuts(changed, T, T+8*DAY, 1) == rolling_cuts(panel, T, T+8*DAY, 1)
    assert not rolling_cuts(panel.slice(3000), T, T+8*DAY, 1)
    pair, daily = dict(conditional(panel, e, [FOLD], 1))['rolling', 1]
    assert pair['complete'][0] and counts(pair)['recall_delta_10m'] == 1
    assert daily['x_false'].sum() == 1 and daily.height == 2
    ci = intervals(pair, daily, 1, 100)
    assert ci['median_delta_undefined'] == 100 and ci['recall_delta_10m_undefined'] > 0
    paired = pair.with_columns(pl.lit(8).alias(RULE))
    assert intervals(paired, daily, 3, 100)['median_delta_lo'] == 2
    pl.concat([d, d.head(1)]).drop(RULE).write_parquet(path)
    with pytest.raises(ValueError, match='duplicate'):
        load_panel(tmp_path, [FOLD], ['A'])


def test_fold_reset_and_labels_do_not_change_fires():
    n = 9*1440
    d = pl.DataFrame({'time': [minute(i) for i in range(n)], 'asset': ['A']*n, 'fold': 1,
                      'y_true': 0, RULE: 0., XGB: [float(i in (7*1440-1, 7*1440, 8*1440-1, 8*1440)) for i in range(n)]})
    e = pl.DataFrame({'asset': ['A'], 'start': [minute(8*1440+35)]})
    def replay(frame):
        return dict(conditional(frame, e, [FOLD], 1))['rolling', 1][1].sort('day')
    first = replay(d)
    assert first['x_fires'].to_list() == [0, 1]
    other = replay(d.with_columns(pl.lit(1).alias('y_true')))
    assert first['x_fires'].equals(other['x_fires']) and other['x_false'].sum() == 0
    assert replay(d.with_columns(pl.when(pl.col('time') >= T+8*DAY).then(2).otherwise(1).alias('fold')))['x_fires'].sum() == 0
