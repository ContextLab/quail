"""Tests for the second round of analysis changes in release 0.3.0:

1. lag-CRP: a lag that was never possible in a list (denominator 0) is NaN
   for that list, and NaNs are skipped when lists are averaged;
2. clustering: a list with exactly two recalls has one transition, which is
   scored;
3. clustering: a transition into or out of an intrusion (or a repeat) is
   skipped instead of being bridged;
4. plotting with ``subjname`` / ``listname`` equal to a name the tidy table
   already uses ('Subject', 'List').

Clustering score of one transition (current -> next): among the presented
items not yet recalled (excluding the current one), the rank of the next
item by closeness to the current item, divided by the size of that pool
(1 = the closest candidate was recalled next; ties share the average rank).
"""
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

import quail
from quail import Egg
from quail.helpers import format2tidy

nan = np.nan


def _crp(pres, rec, **kwargs):
    return Egg(pres=[[pres]], rec=[[rec]]).analyze('lagcrp', **kwargs).data


# ---- 1. lag-CRP: never-possible lags are NaN ------------------------------

def test_lagcrp_never_possible_lags_are_nan():
    # A B [intrusion] E D on a 5-item list (positions A=1 .. E=5)
    #   A->B  lag +1; not yet recalled: B C D E -> denominators +1 +2 +3 +4
    #   B->X, X->E  not counted
    #   E->D  lag -1; A B E recalled, not yet recalled: C D -> -2 -1
    # lag: -5   -4   -3   -2   -1    0   +1   +2   +3   +4   +5
    # num:  0    0    0    0    1    -    1    0    0    0    0
    # den:  0    0    0    1    1    -    1    1    1    1    0
    data = _crp(list('ABCDE'), ['A', 'B', 'X', 'E', 'D'])
    assert list(data.columns) == list(range(-5, 6))
    expected = [nan, nan, nan, 0, 1, nan, 1, 0, 0, 0, nan]
    assert np.allclose(data.values, [expected], equal_nan=True)


def test_lagcrp_outermost_lags_are_always_nan():
    # lag +-list_length would need a position outside the list.  Perfect
    # forward recall of 3 items: A->B (+1 of +1 +2), B->C (+1 of +1)
    # lag: -3   -2   -1    0   +1   +2   +3
    # num:  0    0    0    -    2    0    0
    # den:  0    0    0    -    2    1    0
    data = _crp(list('ABC'), list('ABC'))
    assert np.allclose(data.values, [[nan, nan, nan, nan, 1, 0, nan]], equal_nan=True)


def test_lagcrp_average_skips_nan():
    # list 1: B D A [intrusion] C on a 4-item list
    #   B->D  lag +2; not yet recalled from B: A C D -> -1 +1 +2
    #   D->A  lag -3; not yet recalled from D: A C -> -3 -1
    #   -3: 1/1, -1: 0/2, +1: 0/1, +2: 1/1; other lags 0/0
    # list 2: A B C D: A->B (+1 of +1 +2 +3), B->C (+1 of +1 +2), C->D (+1 of +1)
    #   +1: 3/3, +2: 0/2, +3: 0/1; other lags 0/0
    # lag:     -4   -3   -2   -1    0   +1   +2   +3   +4
    # list 1: nan    1  nan    0  nan    0    1  nan  nan
    # list 2: nan  nan  nan  nan  nan    1    0    0  nan
    # mean:   nan    1  nan    0  nan   .5   .5    0  nan
    egg = Egg(pres=[[list('ABCD'), list('ABCD')]],
              rec=[[['B', 'D', 'A', 'X', 'C'], list('ABCD')]])
    each = egg.analyze('lagcrp').data
    assert np.allclose(each.values, [[nan, 1, nan, 0, nan, 0, 1, nan, nan],
                                     [nan, nan, nan, nan, nan, 1, 0, 0, nan]],
                       equal_nan=True)
    avg = egg.analyze('lagcrp', listgroup=['avg', 'avg']).data
    assert np.allclose(avg.values, [[nan, 1, nan, 0, nan, .5, .5, 0, nan]],
                       equal_nan=True)


def test_lagcrp_ts_keeps_nan():
    # same list as test_lagcrp_never_possible_lags_are_nan, lags -3..3
    data = _crp(list('ABCDE'), ['A', 'B', 'X', 'E', 'D'], ts=3)
    assert np.allclose(data.values, [[nan, 0, 1, nan, 1, 0, 0]], equal_nan=True)


def test_lagcrp_example_data_nan_pattern():
    egg = quail.load_example_data('automatic')
    data = egg.analyze('lagcrp').data
    n = egg.list_length
    values = data.values.astype(float)
    assert list(data.columns) == list(range(-n, n + 1))
    # the outermost lags and lag 0 can never occur
    assert np.isnan(data[-n].values.astype(float)).all()
    assert np.isnan(data[n].values.astype(float)).all()
    assert np.isnan(data[0].values.astype(float)).all()
    # short lags were possible in nearly every list and are probabilities
    assert np.isfinite(data[1].values.astype(float)).mean() > 0.9
    assert np.nanmin(values) >= 0 and np.nanmax(values) <= 1
    # a lag of +15 needs a transition away from the first item while the
    # last item is still available: possible in some lists, not in all
    possible = np.isfinite(data[n - 1].values.astype(float))
    assert 0 < possible.sum() < len(possible)


def test_lagcrp_plot_with_nan_columns():
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1])
    res = egg.analyze('lagcrp', listgroup=['average'] * egg.n_lists)
    assert np.isnan(res.data.values.astype(float)).any()
    ax = quail.plot(res, show=False)
    try:
        assert ax.get_xlabel() == 'Lag'
        plotted = np.concatenate([line.get_ydata() for line in ax.get_lines()])
        assert np.isfinite(plotted.astype(float)).any()
    finally:
        plt.close('all')


# ---- 2. clustering: two recalls are one transition ------------------------

def _category_egg(rec, cats=None):
    cats = cats or {'a': 'X', 'b': 'X', 'c': 'Y', 'd': 'Y'}
    pres = [[[{'item': k, 'category': v} for k, v in cats.items()]]]
    return Egg(pres=pres, rec=[[[{'item': k} for k in rec]]])


def _scores(egg, analysis='fingerprint', **kwargs):
    if analysis == 'fingerprint':
        kwargs.setdefault('features', ['category'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return egg.analyze(analysis, **kwargs).data.values.astype(float)


@pytest.mark.parametrize('rec, category, temporal', [
    # score = (farther + (tied - 1) / 2) / (pool - 1), tied counting the
    # recalled item itself
    # a->b: pool b c d.  category distance from a: 0 1 1 -> b is the closest
    # of 3 -> 2/2.  serial distance from a: 1 2 3 -> closest -> 2/2
    ('ab', 1.0, 1.0),
    # a->c: category distances 0 1 1 -> c ties with d, none farther ->
    # (0 + 1/2)/2 = .25 (was .5).  serial distances 1 2 3 -> one farther ->
    # 1/2 (was 2/3)
    ('ac', 0.25, 0.5),
    # a->d: category as for a->c -> .25 (was .5).  serial: farthest of 3 ->
    # 0 (was 1/3)
    ('ad', 0.25, 0.0),
    # d->c: pool a b c.  category distance from d: 1 1 0 -> closest -> 2/2.
    # serial distance from d: 3 2 1 -> closest -> 2/2
    ('dc', 1.0, 1.0),
])
def test_two_recalls_are_scored(rec, category, temporal):
    egg = _category_egg(rec)
    assert _scores(egg) == pytest.approx(np.array([[category]]))
    assert _scores(egg, 'temporal') == pytest.approx(np.array([[temporal]]))


@pytest.mark.parametrize('rec', [
    ['a'],             # one recall: no transition
    ['a', 'x'],        # two recalls, one an intrusion
    ['x', 'y'],        # two intrusions
    ['a', 'a'],        # two recalls of the same item: one scoreable recall
    [],                # nothing recalled
])
def test_fewer_than_two_scoreable_recalls_is_nan(rec):
    egg = _category_egg(rec) if rec else Egg(
        pres=[[[{'item': k, 'category': 'X'} for k in 'abcd']]], rec=[[[]]])
    assert np.isnan(_scores(egg)).all()
    assert np.isnan(_scores(egg, 'temporal')).all()


def test_two_recalls_with_permutation():
    # a->b is the best possible transition and b->a is too (pool a c d at
    # category distance 0 1 1), so both orders score 1: every permutation
    # ties with the observed order and counts one half
    egg = _category_egg('ab')
    data = _scores(egg, permute=True, n_perms=20)
    assert data == pytest.approx(np.array([[0.5]]))


# ---- 3. clustering: transitions through an intrusion are skipped ----------

SIX = {'a': 'X', 'b': 'X', 'c': 'X', 'd': 'Y', 'e': 'Y', 'f': 'Y'}


def test_intrusion_in_the_middle_category():
    # a [intrusion] f e b on the list a b c (category X) d e f (category Y)
    #   a->x, x->f  skipped (the old code scored a->f: pool b c d e f at
    #               0 0 1 1 1 -> f ties for ranks 1-3 -> 2/5)
    #   f->e  pool b c d e (a and f recalled) at 1 1 0 0 -> 2 farther, 2
    #         tied -> (2 + 1/2)/3 = 5/6
    #   e->b  pool b c d at 1 1 0 -> 0 farther, 2 tied -> (0 + 1/2)/2 = 1/4
    egg = _category_egg(['a', 'x', 'f', 'e', 'b'], SIX)
    expected = (5 / 6 + 1 / 4) / 2
    assert expected == pytest.approx(13 / 24)   # was 0.6875
    assert _scores(egg) == pytest.approx(np.array([[expected]]))


def test_intrusion_in_the_middle_temporal():
    # same recall sequence; serial positions a=1 .. f=6
    #   a->x, x->f  skipped (the old code scored a->f: farthest of 5 -> 1/5)
    #   f->e  pool b c d e at 4 3 2 1 -> closest of 4 -> 3/3
    #   e->b  pool b c d at 3 2 1 -> farthest of 3 -> 0/2
    egg = _category_egg(['a', 'x', 'f', 'e', 'b'], SIX)
    expected = (1 + 0) / 2   # was (1 + 1/3) / 2
    assert _scores(egg, 'temporal') == pytest.approx(np.array([[expected]]))


def test_only_transitions_through_an_intrusion_is_nan():
    # a [intrusion] d: neither transition joins two list items
    egg = _category_egg(['a', 'x', 'd'])
    assert np.isnan(_scores(egg)).all()
    assert np.isnan(_scores(egg, 'temporal')).all()
    assert np.isnan(_scores(egg, permute=True, n_perms=10)).all()


def test_intrusions_at_the_ends_do_not_change_the_score():
    # [intrusion] a b [intrusion]: only a->b (closest of b c d -> 1)
    assert _scores(_category_egg(['x', 'a', 'b', 'y'])) == pytest.approx(np.array([[1.0]]))
    # a c [intrusion]: only a->c (c ties with d, none farther: (0 + 1/2)/2
    # = 0.25; was 0.5)
    assert _scores(_category_egg(['a', 'c', 'x'])) == pytest.approx(np.array([[0.25]]))


def test_intrusion_does_not_shrink_the_pool():
    # a b [intrusion] c d on the 4-item list
    #   a->b  pool b c d at 0 1 1 -> 2/2
    #   b->x, x->c  skipped
    #   c->d  pool d (a b c recalled; the intrusion removes nothing): a
    #         single candidate, no score
    egg = _category_egg(['a', 'b', 'x', 'c', 'd'])
    assert _scores(egg) == pytest.approx(np.array([[1.0]]))
    # a c [intrusion] b d
    #   a->c  pool b c d at 0 1 1 -> (0 + 1/2)/2 = .25
    #   b->d  pool d: a single candidate, no score
    egg = _category_egg(['a', 'c', 'x', 'b', 'd'])
    assert _scores(egg) == pytest.approx(np.array([[0.25]]))   # was 0.75


def test_repeat_in_the_middle_is_skipped():
    # a b a d c: a->b (2/2); b->a, a->d skipped (a is a repeat);
    # d->c: pool c, a single candidate: no score
    egg = _category_egg(['a', 'b', 'a', 'd', 'c'])
    assert _scores(egg) == pytest.approx(np.array([[1.0]]))


def test_intrusion_with_permutation_is_reproducible_and_bounded():
    egg = _category_egg(['a', 'x', 'f', 'e', 'b'], SIX)
    np.random.seed(3)
    one = _scores(egg, permute=True, n_perms=50)
    np.random.seed(3)
    two = _scores(egg, permute=True, n_perms=50)
    assert np.array_equal(one, two)
    assert 0 <= one[0, 0] <= 1


def test_example_data_lists_with_intrusions_are_scored():
    egg = quail.load_example_data('automatic')
    temporal = egg.analyze('temporal').data.values.astype(float)
    assert temporal.shape == (egg.n_subjects * egg.n_lists, 1)
    finite = temporal[np.isfinite(temporal)]
    assert len(finite) > 0.9 * len(temporal)
    assert finite.min() >= 0 and finite.max() <= 1
    # people recall neighboring items together more often than chance (0.5)
    assert finite.mean() > 0.55


# ---- 4. plotting when subjname / listname is 'Subject' / 'List' -----------

@pytest.fixture(scope='module')
def small_egg():
    return quail.load_example_data('automatic').crack(subjects=[0, 1, 2])


@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'pfr', 'lagcrp',
                                      'fingerprint', 'temporal'])
@pytest.mark.parametrize('names', [dict(subjname='Subject'),
                                   dict(listname='List'),
                                   dict(subjname='Subject', listname='List'),
                                   dict(subjname='List', listname='Subject')])
def test_plot_with_colliding_names(small_egg, analysis, names):
    res = small_egg.analyze(analysis, listgroup=['early'] * 4 + ['late'] * 4)
    assert list(res.data.index.names) == ['Subject', 'List']
    for plot_type in ('subject', 'list'):
        ax = quail.plot(res, plot_type=plot_type, show=False, **names)
        try:
            assert len(ax.lines) + len(ax.patches) + len(ax.collections) > 0
        finally:
            plt.close('all')


def test_format2tidy_subjname_equal_to_index_name(small_egg):
    res = small_egg.analyze('accuracy', listgroup=['early'] * 4 + ['late'] * 4)
    data = res.data
    groups = ['g1', 'g1', 'g2']
    tidy = format2tidy(data, 'Subject', 'List', groups, analysis='accuracy')
    # 3 subjects x 2 list groups; the 'Subject' column holds the group labels
    assert list(tidy.columns) == ['Subject', 'List', 'Accuracy']
    assert tidy.shape == (6, 3)
    assert list(tidy['Subject']) == ['g1', 'g1', 'g1', 'g1', 'g2', 'g2']
    assert list(tidy['List']) == ['early', 'late'] * 3
    assert np.allclose(tidy['Accuracy'].values.astype(float),
                       data.values.astype(float).ravel())
    # with another name the subject column is kept next to the group column
    other = format2tidy(data, 'Group', 'Half', groups, analysis='accuracy')
    assert list(other.columns) == ['Subject', 'Half', 'Accuracy', 'Group']
    assert list(other['Group']) == list(tidy['Subject'])
    assert list(other['Half']) == list(tidy['List'])
    assert list(other['Subject']) == [0, 0, 1, 1, 2, 2]


def test_format2tidy_lagcrp_positions_with_colliding_names(small_egg):
    res = small_egg.analyze('lagcrp', listgroup=['avg'] * 8)
    tidy = format2tidy(res.data, 'Subject', 'List', [0, 1, 2], analysis='lagcrp')
    n = small_egg.list_length
    assert list(tidy.columns) == ['Subject', 'List',
                                  'Conditional Response Probability', 'Position']
    assert tidy.shape == (3 * (2 * n + 1), 4)
    assert list(tidy['Position']) == list(range(-n, n + 1)) * 3
    assert list(tidy['Subject']) == [s for s in (0, 1, 2) for _ in range(2 * n + 1)]
    assert np.allclose(tidy['Conditional Response Probability'].values.astype(float),
                       res.data.values.astype(float).ravel(), equal_nan=True)
