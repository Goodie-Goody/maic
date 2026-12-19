from datetime import datetime, timedelta

import polars as pl

from maic.config import load_config
from maic.evaluate.metrics import event_metrics, event_metrics_fast, lead_time


def test_expired_warning_and_confirmed_lead():
    times = [datetime(2026, 1, 1) + timedelta(minutes=i) for i in range(91)]
    pred = pl.DataFrame({'time': times, 'asset': ['BTC'] * 91,
                         'prob': [float(i in (0, 1, 25, 26)) for i in range(91)]})
    assert lead_time(pred, 'BTC', times[90], 30, .5, 2, 60) is None
    assert lead_time(pred, 'BTC', times[30], 30, .5, 2.5, 60) is None
    events = pl.DataFrame({'asset': ['BTC', 'BTC'], 'start': [times[31], times[90]]})
    result = event_metrics_fast(pred, events, 30, .5, 2, 60, lead_cutoffs=(5, 30))
    assert result['event_recall_at_30m'] == .5
    assert result['event_recall_at_5m'] == .5
    events = events.with_columns(pl.col('start') + pl.duration(minutes=1))
    result = event_metrics_fast(pred, events, 30, .5, 2, 60, lead_cutoffs=(6, 7))
    assert result['event_recall_at_6m'] == 1
    assert result['event_recall_at_7m'] == 0
    assert event_metrics(pred, events, 30, .5, 2, 60)['event_recall_at_10m'] == 0


def test_exploratory_configs():
    base = load_config('configs/check_clock_depth.yaml')
    assert base.model.name == 'logreg' and len(base.feature_columns) == 6
    check = load_config('configs/fresh/check_no_clock.yaml')
    full = load_config('configs/fresh/dev_xgboost_both_rel.yaml')
    assert check.split == full.split and check.model == full.model
    assert set(check.feature_groups) == set(full.feature_groups) - {'clock'}
