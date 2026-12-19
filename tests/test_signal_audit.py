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
