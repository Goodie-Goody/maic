import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from maic.signal_audit import lagged_signals, calibrated_scores


def test_peer_excludes_self_and_future():
    t = datetime(2026, 1, 1)
    df = pl.DataFrame({'asset': ['a','b']*3, 'venue': ['A','B']*3, 'symbol': ['BTC']*6,
                       'time': [t+timedelta(minutes=i) for i in (0,0,1,1,3,3)],
                       'relbook_depth_vs_line': [1.,2.,3.,4.,5.,6.], 'OFI_60s': [0.]*6})
    out = lagged_signals(df).sort('time','asset')
    assert out['peer_depth'].to_list() == [None,None,2.,1.,None,None]
    assert out.head(4).equals(lagged_signals(df.head(4)).sort('time','asset'))
    with pytest.raises(ValueError):
        lagged_signals(pl.concat([df, df]))


@pytest.mark.parametrize('local', [[], [float('nan')], [None]])
def test_peer_survives_missing_local_depth(local):
    t = datetime(2026, 1, 1)
    venues = ['B'] + ['A'] * len(local) + ['A', 'B']
    df = pl.DataFrame({'asset': venues, 'venue': venues, 'symbol': ['BTC']*len(venues),
                       'time': [t]*(1+len(local)) + [t+timedelta(minutes=1)]*2,
                       'relbook_depth_vs_line': [2., *local, 3., 4.], 'OFI_60s': [1.]*len(venues)})
    current = lagged_signals(df).filter(pl.col('time') > t).sort('asset')
    assert current['peer_depth'].to_list() == [2., None]
    assert current['depth_change'].to_list() == [None, 2.]
    if not local:
        assert current['flow_change'][0] is None


def test_skips_incomplete_folds(monkeypatch, capsys):
    import maic.signal_audit as audit
    cfg = audit.load_config('configs/v2_xgboost_both_rel.yaml')
    folds = audit.make_folds(cfg.split.folds, 30, 60)
    assets = [s for s in cfg.assets if not s.startswith('okx.')]
    f = folds[-1]
    times = [f.train_start, f.train_cut-timedelta(hours=1), f.test_start]
    data = pl.DataFrame({'asset': assets, 'time': [t for t in times for _ in range(2)],
                         'target': [0, 1]*3, 'relbook_depth_vs_line': [1.]*6})
    monkeypatch.setattr('sys.argv', ['signal_audit'])
    monkeypatch.setattr(audit.xgboost, '__version__', '3.2.0')
    monkeypatch.setattr(audit, 'load_dataset', lambda cfg: data)
    monkeypatch.setattr(audit, 'load_events', lambda cfg: data.rename({'time': 'start'}))
    monkeypatch.setattr(audit, 'add_relative_features', lambda df, groups: df)
    monkeypatch.setattr(audit, 'lagged_signals', lambda df: df)
    monkeypatch.setattr(audit, 'score_fold', lambda *args: {'calibrated': np.array([.1, .9])})
    monkeypatch.setattr(audit, 'audit_fold', lambda *args: {})
    audit.main()
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert all('skipped' in r for r in rows[:13])
    assert rows[13]['fold'] == 14 and rows[-1]['all']['rows'] == 2
    data = data.with_columns(pl.lit(0).alias('target'))
    with pytest.raises(ValueError, match='No usable'):
        audit.main()


def test_hybrid_uses_depth_when_scores_are_constant():
    p = np.full(4, .3)
    d = np.array([-1.,1.,-1.,1.])
    scores = dict(calibrated_scores(p,p,[1,0,1,0],d,d))
    assert np.ptp(scores['calibrated']) == 0
    assert scores['hybrid'][0] > scores['hybrid'][1]


def test_fold_smoke():
    from maic.signal_audit import audit_fold, load_config
    cfg = load_config('configs/v2_xgboost_both_rel.yaml')
    cfg.model.params.update(n_estimators=2, n_jobs=1)
    t = datetime(2026, 1, 1, 23, 30)
    def frame(day):
        return lagged_signals(pl.DataFrame({'asset': ['a']*60, 'venue': ['A']*60, 'symbol': ['BTC']*60,
            'time': [t+timedelta(days=day, minutes=i) for i in range(60)], cfg.label_column: [0,1]*30,
            'relbook_depth_vs_line': [1.,2.]*30, 'clock_fri': [0]*60,
            'book_depth_2bps_min': [2.,3.]*30, 'OFI_60s': [0.,1.]*30}))
    events = pl.DataFrame({'asset':['a'], 'start':[t+timedelta(days=2, minutes=40)],
                           'duration_s':[300], 'start_censored':[False]})
    r = audit_fold(cfg, frame(0), frame(1), frame(2), events)
    assert r['full']['brier_delta']['estimate'] == 0
    assert r['peer']['long_events'] == 1
    assert {'local_calibrated', 'peer_calibrated', 'trade_calibrated', 'book_calibrated'} <= r.keys()


def test_pooled_pairs_assets_and_preserves_fold_sizes():
    from maic.signal_audit import pooled
    t = datetime(2026, 1, 1)
    panel = pl.DataFrame({'fold': [1, 1, 2], 'time': [t, t, t+timedelta(days=31)],
                          'target': [0, 1, 1], 'calibrated': [0., 1., 0.], 'local_calibrated': [1., 0., 1.]})
    # Each fold has one day. Every draw must retain both rows of the first day.
    r = pooled(panel)['local_calibrated']
    assert r['folds_better'] == 1
    assert r['delta_vs_calibrated'] == pytest.approx(1/3)
    assert r['ci95'] == pytest.approx([1/3, 1/3])
