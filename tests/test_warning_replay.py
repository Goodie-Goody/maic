import numpy as np
import pytest

from pipeline.warning_replay import allocation_cut, budget_flags, dispatch, placebo


def test_first_crossing_with_ties_gaps_and_merging_runs():
    rank = np.array([[2., 1., 1., np.inf, 2., 2., 3., 1., 1.]])
    negative = np.ones_like(rank, bool)
    negative[0, 1] = False
    # At rank 1, two runs fire. Rank 2 moves the first fire to a positive target.
    # Rank 3 joins the final two runs. The missing minute never enters.
    assert allocation_cut(rank, negative, 2) == 1
    with pytest.raises(ValueError, match='unreachable'):
        allocation_cut(rank, negative, 3)


def test_budget_breaks_only_boundary_ties():
    flags = budget_flags(np.array([9., 2., 2., 2., 1.]), 3, np.random.default_rng(42))
    assert flags[0] and not flags[-1] and flags.sum() == 3


def test_no_credit_until_midnight_strictly_after_delay():
    base = np.zeros((2, 4320), bool)
    base[:, [1345, 1350]] = True
    off = ~base
    extra = np.zeros_like(base)
    extra[:, [1450, 2890, 2930]] = True
    y = np.zeros_like(base, int)
    y[1, 1350] = -1  # unknown outcomes cannot fund additions
    keep, sent, eligible = dispatch(base, extra, off, y, np.ones(4320, bool))
    assert keep.sum() == 2
    assert np.argwhere(sent & ~keep).tolist() == [[0, 2890]]
    control = placebo(keep, sent, eligible, np.random.default_rng(9))
    assert (control & ~keep).reshape(2, 3, 1440).sum(axis=(0, 2)).tolist() == [0, 0, 1]
