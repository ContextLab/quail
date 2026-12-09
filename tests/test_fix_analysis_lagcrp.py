"""Regression tests for lag-CRP (intrusions, repeats, ``ts``) and accuracy
on ragged lists (release 0.3.0).

Lag-CRP convention (Kahana, 1996): a transition counts only when both items
are correct recalls that have not been recalled before; for each counted
transition, every list position not yet recalled adds one to the denominator
of its lag.  Lags that were never possible in a list (denominator 0,
including lag 0 and lags of plus or minus the list length) are NaN, and NaNs
are skipped when lists are averaged.
"""
import numpy as np
import pandas as pd
import pytest

import quail
from quail import Egg
from tests.conftest import murdock_subset

nan = np.nan


def _crp(pres, rec, **kwargs):
    return Egg(pres=[[pres]], rec=[[rec]]).analyze('lagcrp', **kwargs).data


def test_lagcrp_intrusion_breaks_the_transition():
    # A B [intrusion] E D on a 5-item list
    #   A->B  lag +1; still possible from A: B C D E  -> lags +1 +2 +3 +4
    #   B->X, X->E  not counted (intrusion), in numerator or denominator
    #   E->D  lag -1; A B E recalled, so possible: C D -> lags -2 -1
    data = _crp(list('ABCDE'), ['A', 'B', 'X', 'E', 'D'])
    assert list(data.columns) == list(range(-5, 6))
    # denominators: -2: 1, -1: 1, +1: 1, +2: 1, +3: 1, +4: 1; lags -5 -4 -3
    # and +5 were never possible -> NaN
    expected = [nan, nan, nan, 0, 1, nan, 1, 0, 0, 0, nan]
    assert np.allclose(data.values, [expected], equal_nan=True)
    # in particular B->E must not be scored as a lag +3 transition
    assert data[3].iloc[0] == 0


def test_lagcrp_only_intrusion_transitions_is_nan():
    # A [intrusion] D: no transition between two correct recalls
    data = _crp(list('ABCD'), ['A', 'X', 'D'])
    assert data.shape == (1, 9)
    assert np.isnan(data.values).all()


def test_lagcrp_repeat_excluded_from_numerator_and_denominator():
    # A B A C D on a 4-item list
    #   A->B  lag +1; possible from A: B C D -> +1 +2 +3
    #   B->A  not counted (A is a repeat)
    #   A->C  not counted (leaves a repeat)
    #   C->D  lag +1; A B C recalled, possible: D -> +1
    # +1: 2/2, +2: 0/1, +3: 0/1, everything else never possible (NaN)
    data = _crp(list('ABCD'), ['A', 'B', 'A', 'C', 'D'])
    expected = [nan, nan, nan, nan, nan, 1, 0, 0, nan]
    assert np.allclose(data.values, [expected], equal_nan=True)


def test_lagcrp_repeated_item_stays_unavailable():
    # A C A B D on a 4-item list
    #   A->C  lag +2; possible from A: B C D -> +1 +2 +3
    #   C->A, A->B  not counted (repeat of A)
    #   B->D  lag +2; A C B recalled, possible: D -> +2
    # +1: 0/1, +2: 2/2, +3: 0/1, everything else never possible (NaN)
    data = _crp(list('ABCD'), ['A', 'C', 'A', 'B', 'D'])
    expected = [nan, nan, nan, nan, nan, 0, 1, 0, nan]
    assert np.allclose(data.values, [expected], equal_nan=True)


def test_lagcrp_fractional_denominators():
    # B D A [intrusion] C on a 4-item list
    #   B->D  lag +2; possible from B: A C D -> -1 +1 +2
    #   D->A  lag -3; B D recalled, possible: A C -> -3 -1
    #   A->X, X->C  not counted
    # -3: 1/1, -1: 0/2, +1: 0/1, +2: 1/1; -4 -2 +3 +4 never possible (NaN)
    one = _crp(list('ABCD'), ['B', 'D', 'A', 'X', 'C'])
    assert np.allclose(one.values, [[nan, 1, nan, 0, nan, 0, 1, nan, nan]], equal_nan=True)
    # A B C D: A->B (+1 of +1 +2 +3), B->C (+1 of +1 +2), C->D (+1 of +1)
    # +1: 3/3, +2: 0/2, +3: 0/1; all other lags never possible (NaN)
    two = _crp(list('ABCD'), list('ABCD'))
    assert np.allclose(two.values, [[nan, nan, nan, nan, nan, 1, 0, 0, nan]], equal_nan=True)
    # the two lists averaged within one subject, skipping NaN:
    # -3: 1 (list one only), -1: 0 (list one only), +1: (0 + 1)/2,
    # +2: (1 + 0)/2, +3: 0 (list two only); -4 -2 +4 NaN in both lists
    egg = Egg(pres=[[list('ABCD'), list('ABCD')]],
              rec=[[['B', 'D', 'A', 'X', 'C'], list('ABCD')]])
    avg = egg.analyze('lagcrp', listgroup=['avg', 'avg']).data
    assert np.allclose(avg.values, [[nan, 1, nan, 0, nan, .5, .5, 0, nan]], equal_nan=True)


def test_lagcrp_ts_limits_the_lags():
    pres, rec = list('ABCDE'), ['A', 'B', 'X', 'E', 'D']
    full = _crp(pres, rec)
    data = _crp(pres, rec, ts=2)
    assert list(data.columns) == [-2, -1, 0, 1, 2]
    assert np.allclose(data.values, [[0, 1, nan, 1, 0]], equal_nan=True)
    assert np.allclose(data.values, full[[-2, -1, 0, 1, 2]].values, equal_nan=True)
    three = _crp(pres, rec, ts=3)
    assert list(three.columns) == [-3, -2, -1, 0, 1, 2, 3]
    # lag -3 was never possible in this list (see the first test) -> NaN
    assert np.allclose(three.values, [[nan, 0, 1, nan, 1, 0, 0]], equal_nan=True)
    assert list(_crp(pres, rec, ts=5).columns) == list(range(-5, 6))


def test_lagcrp_ts_out_of_range_raises():
    for bad in (6, -1):
        with pytest.raises(ValueError):
            _crp(list('ABCDE'), list('ABC'), ts=bad)


def test_lagcrp_ts_on_example_data():
    egg = quail.load_example_data().crack(subjects=[0, 1])
    full = egg.analyze('lagcrp').data
    part = egg.analyze('lagcrp', ts=3).data
    assert list(part.columns) == [-3, -2, -1, 0, 1, 2, 3]
    assert part.shape == (full.shape[0], 7)
    assert np.allclose(part.values, full[list(range(-3, 4))].values, equal_nan=True)
    assert np.nanmax(full.values) <= 1 and np.nanmin(full.values) >= 0


# ---- accuracy on ragged lists ---------------------------------------------

def test_accuracy_uses_each_lists_own_length():
    # a 2-item list next to a 4-item list
    egg = Egg(pres=[[['a', 'b'], ['c', 'd', 'e', 'f']]],
              rec=[[['b', 'a'], ['c', 'zzz', 'c', 'd']]])
    assert egg.list_length == 4
    acc = egg.analyze('accuracy').data.values
    # 2 of 2; then 2 distinct correct of 4 (a repeat and an intrusion ignored)
    assert np.allclose(acc, [[1.0], [0.5]])
    avg = egg.analyze('accuracy', listgroup=['all', 'all']).data.values
    assert np.allclose(avg, [[0.75]])


def test_accuracy_murdock_matches_direct_count():
    # test subset of the hosted Murdock (1962) dataset 'Murd62a' (two subjects of
    # each of its six conditions)
    egg = murdock_subset()
    # one subject for each list length in the data set (10 to 40 items)
    n_shown = egg.get_pres_items().notnull().sum(axis=1)
    by_length = n_shown.groupby(level=0).first()
    assert sorted(by_length.unique()) == [10, 15, 20, 30, 40]
    subjects = [int(by_length[by_length == n].index[0]) for n in (10, 15, 20, 30, 40)]
    egg = egg.crack(subjects=subjects)
    assert egg.list_length == 40
    acc = egg.analyze('accuracy').data
    pres, rec = egg.get_pres_items(), egg.get_rec_items()
    lengths = set()
    for idx in pres.index:
        shown = [x for x in pres.loc[idx] if not pd.isnull(x)]
        said = set(x for x in rec.loc[idx] if not pd.isnull(x))
        expected = len(said & set(shown)) / len(shown)
        assert float(acc.loc[idx].iloc[0]) == pytest.approx(expected)
        lengths.add(len(shown))
    assert lengths == {10, 15, 20, 30, 40}
    assert len(pres.index) == 5 * egg.n_lists
    # accuracy must agree with the mean of the serial position curve
    spc = egg.analyze('spc').data
    assert np.allclose(acc.values[:, 0], np.nanmean(spc.values, axis=1))
