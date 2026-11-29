"""Walk-forward splits defined by TIME, not by row counts.

For a target that looks ``horizon`` minutes ahead, a training row at time t
"knows" what happens up to t + horizon. So training rows are cut at

    test_start - horizon - embargo

which guarantees no training label overlaps the test period. Because the
cut is a timestamp, it is the same for every asset and works for pooled data
(v1 dropped 30 ROWS, which was ~5 min per asset and ~100 s pooled -- B1).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import polars as pl


def _ts(s: str) -> datetime:
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


@dataclass
class Fold:
    number: int
    train_start: datetime
    train_cut: datetime        # last allowed training timestamp (exclusive)
    test_start: datetime
    test_end: datetime

    def train_mask(self) -> pl.Expr:
        return (pl.col("time") >= self.train_start) & (pl.col("time") < self.train_cut)

    def test_mask(self) -> pl.Expr:
        return (pl.col("time") >= self.test_start) & (pl.col("time") < self.test_end)


def make_folds(fold_specs, horizon_minutes: float, embargo_minutes: float) -> list[Fold]:
    folds = []
    for i, (tr_s, tr_e, te_s, te_e) in enumerate(fold_specs, start=1):
        tr_s, tr_e, te_s, te_e = map(_ts, (tr_s, tr_e, te_s, te_e))
        if not tr_s < tr_e <= te_s < te_e:
            raise ValueError(f"fold {i}: need train_start < train_end <= test_start < test_end")
        cut = min(tr_e, te_s - timedelta(minutes=horizon_minutes + embargo_minutes))
        folds.append(Fold(i, tr_s, cut, te_s, te_e))
    return folds


def split(df: pl.DataFrame, fold: Fold) -> tuple[pl.DataFrame, pl.DataFrame]:
    tz = df.schema["time"].time_zone
    f = fold
    if tz is None:  # compare naive data with naive bounds
        f = Fold(fold.number, *(d.replace(tzinfo=None) for d in
                                (fold.train_start, fold.train_cut, fold.test_start, fold.test_end)))
    return df.filter(f.train_mask()), df.filter(f.test_mask())
