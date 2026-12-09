"""Regression tests for fingerprint/temporal clustering fixes (release 0.3.0):
match='best', a single feature given as a string, NaN under permutation and
the joblib-based ``parallel`` option.

Clustering score of one transition (current -> next): among the presented
items not yet recalled (excluding the current one), the rank of the next
item by closeness to the current item, divided by the size of that pool
(1 = the closest candidate was recalled next; ties share the average rank).
"""
import warnings

import numpy as np
import pytest

import quail
from quail import Egg
from quail.analysis.clustering import fingerprint_helper


def _category_egg(rec):
    cats = {'a': 'X', 'b': 'X', 'c': 'Y', 'd': 'Y'}
    pres = [[[{'item': k, 'category': v} for k, v in cats.items()]]]
    return Egg(pres=pres, rec=[[[{'item': k} for k in rec]]])


# ---- item 6: one feature given as a string --------------------------------

def test_single_feature_as_string():
    egg = _category_egg('abcd')
    # score = (farther + (tied - 1) / 2) / (pool - 1)
    # a->b: pool b c d at distance 0 1 1 -> 2 farther -> 2/2 = 1
    # b->c: pool c d at distance 1 1 (tie) -> (0 + 1/2)/1 = 0.5
    # c->d: pool d, a single candidate -> no score
    expected = (1 + 0.5) / 2   # was (1 + 0.75 + 1) / 3
    as_string = egg.analyze('fingerprint', features='category').data
    as_list = egg.analyze('fingerprint', features=['category']).data
    assert list(as_string.columns) == ['category']
    assert as_string.values == pytest.approx(np.array([[expected]]))
    assert as_list.values == pytest.approx(np.array([[expected]]))
    assert fingerprint_helper(egg, features='category') == pytest.approx([expected])


# ---- item 5: match='best' --------------------------------------------------

def _best_egg():
    # presented positions on a line: a=0, b=10, c=20, d=30 (both lists)
    pres = [[[{'item': k, 'pos': p} for k, p in zip('abcd', [0, 10, 20, 30])]] * 2]
    # list 0: recalls nearest to a, b, d, c
    #   a->b: pool b c d at 10 20 30 -> closest -> 1
    #   b->d: pool c d at 10 20 -> farthest of 2 -> 0
    #   d->c: pool c, a single candidate -> no score        mean 0.5
    # list 1: recalls nearest to a, a, b, c, d, d (longer than the list, so
    # list 0's recalls are NaN padded)
    #   a->a, a->b: not counted (repeat of a)
    #   b->c: pool c d at 10 20 -> closest -> 1
    #   c->d: pool d, a single candidate -> no score
    #   d->d: not counted                                   mean 1
    rec = [[[{'item': 'r%d' % i, 'pos': p} for i, p in enumerate([1, 11, 29, 21])],
            [{'item': 'r%d' % i, 'pos': p} for i, p in enumerate([0, 0.5, 10, 20, 30, 29])]]]
    return Egg(pres=pres, rec=rec)


def test_best_match_hand_computed():
    egg = _best_egg()
    assert egg.rec.shape == (2, 6)
    data = egg.analyze('fingerprint', match='best', features=['pos']).data
    assert data.values == pytest.approx(np.array([[0.5], [1.0]]))   # was 2.5/3, 1
    # exact matching finds no recalled item on the list at all
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        exact = egg.analyze('fingerprint', match='exact', features=['pos']).data
    assert np.isnan(exact.values).all()


def test_best_match_equals_exact_when_recalls_are_presented_items():
    feats = {'a': 0., 'b': 1., 'c': 3., 'd': 7., 'e': 15.}
    pres = [[[{'item': k, 'size': v} for k, v in feats.items()]]]
    rec = [[[{'item': k, 'size': feats[k]} for k in 'cabed']]]
    egg = Egg(pres=pres, rec=rec)
    best = egg.analyze('fingerprint', match='best', features=['size']).data.values
    exact = egg.analyze('fingerprint', match='exact', features=['size']).data.values
    # c->a: pool a b d e at 3 2 4 12 -> 2 farther (d e) -> 2/3
    # a->b: pool b d e at 1 7 15 -> closest -> 2/2
    # b->e: pool d e at 6 14 -> farthest of 2 -> 0/1
    # e->d: pool d, a single candidate -> no score
    expected = (2 / 3 + 1 + 0) / 3   # was (0.75 + 1 + 0.5 + 1) / 4
    assert exact == pytest.approx(np.array([[expected]]))
    assert best == pytest.approx(np.array([[expected]]))


def test_best_match_with_permutation_small():
    egg = _best_egg()
    np.random.seed(0)
    data = egg.analyze('fingerprint', match='best', features=['pos'],
                       permute=True, n_perms=200).data.values
    assert data.shape == (2, 1)
    # list 1 already has the highest possible score (1): no shuffle can beat
    # it, so its corrected score is at least 0.5 (ties count one half)
    assert 0.5 <= data[1, 0] <= 1
    assert 0 <= data[0, 0] <= 1


@pytest.mark.parametrize('analysis', ['fingerprint', 'temporal'])
def test_best_match_naturalistic(analysis):
    egg = quail.load_example_data('naturalistic')
    assert egg.rec.shape[1] < egg.pres.shape[1]
    n_recalls = [sum(isinstance(c.get('topics'), np.ndarray) for c in row)
                 for row in egg.rec.values]
    assert min(n_recalls) < max(n_recalls)   # recalls are NaN padded
    data = egg.analyze(analysis, match='best').data
    n_cols = 1 if analysis == 'temporal' else len(egg.feature_names)
    assert data.shape == (egg.n_subjects, n_cols)
    values = data.values.astype(float)
    assert np.isfinite(values).all()
    assert (values >= 0).all() and (values <= 1).all()
    if analysis == 'fingerprint':
        assert list(data.columns) == list(egg.feature_names)
        topics = data['topics'].values.astype(float)
        # recall of a narrative follows the story: successive recalls match
        # nearby events, which are similar in topic space
        assert topics.mean() > 0.5
        assert len(np.unique(topics.round(6))) > 1


@pytest.mark.parametrize('analysis', ['fingerprint', 'temporal'])
def test_best_match_naturalistic_with_permutation(analysis):
    egg = quail.load_example_data('naturalistic').crack(subjects=[0, 1, 2])
    np.random.seed(1)
    data = egg.analyze(analysis, match='best', permute=True, n_perms=25).data
    values = data.values.astype(float)
    assert values.shape[0] == 3
    assert np.isfinite(values).all()
    assert (values >= 0).all() and (values <= 1).all()
    # corrected scores are counts of permutations in halves
    assert np.allclose(values * 25 * 2, np.round(values * 25 * 2))


def test_best_match_long_recall_short_list():
    # more recalls than presented items used to raise IndexError
    pres = [[[{'item': k, 'pos': p} for k, p in zip('abc', [0, 10, 20])]]]
    rec = [[[{'item': 'r%d' % i, 'pos': p} for i, p in enumerate([20, 19, 0, 1, 10, 11, 9])]]]
    egg = Egg(pres=pres, rec=rec)
    # maps to c c a a b b b: c->c no; c->a no (leaves a repeat); a->a no;
    # a->b no; b->b no; b->b no  -> no countable transition
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        data = egg.analyze('fingerprint', match='best', features=['pos']).data.values
    assert np.isnan(data).all()
    rec = [[[{'item': 'r%d' % i, 'pos': p} for i, p in enumerate([20, 0, 1, 10, 11, 9])]]]
    egg = Egg(pres=pres, rec=rec)
    # maps to c a a b b b: c->a pool a b at 20 10 -> farthest of 2 -> 0
    # (was 0.5); nothing else countable
    data = egg.analyze('fingerprint', match='best', features=['pos']).data.values
    assert data == pytest.approx(np.array([[0.0]]))


# ---- item 9: NaN observed score stays NaN under permutation ---------------

def test_permute_nan_score_stays_nan():
    # three recalls, only one of them on the list: no transition to score
    egg = _category_egg(['a', 'x', 'y'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        plain = egg.analyze('fingerprint', features=['category']).data.values
        permuted = egg.analyze('fingerprint', features=['category'],
                               permute=True, n_perms=10).data.values
        temporal = egg.analyze('temporal', permute=True, n_perms=10).data.values
    assert np.isnan(plain).all()
    assert np.isnan(permuted).all()
    assert np.isnan(temporal).all()


def test_permute_scores_are_proportions():
    np.random.seed(2)
    egg = _category_egg('abcd')
    data = egg.analyze('fingerprint', features=['category'], permute=True,
                       n_perms=100).data.values
    # the observed order has the best possible score, so no permutation is
    # higher; ties count one half
    assert 0.5 <= data[0, 0] <= 1


# ---- item 7: parallel ------------------------------------------------------

def test_parallel_fingerprint_identical_to_serial():
    egg = quail.load_example_data().crack(subjects=[0, 1, 2, 3])
    serial = egg.analyze('fingerprint', parallel=False)
    par = egg.analyze('fingerprint', parallel=True, n_jobs=2)
    assert serial.data.shape == (egg.n_subjects * egg.n_lists, len(egg.feature_names))
    assert serial.data.index.equals(par.data.index)
    assert list(serial.data.columns) == list(par.data.columns)
    assert np.array_equal(serial.data.values.astype(float),
                          par.data.values.astype(float), equal_nan=True)
    assert np.isfinite(serial.data.values.astype(float)).any()


def test_parallel_within_one_chunk_identical_to_serial():
    # a single (subject group, list group) chunk holding many lists
    egg = quail.load_example_data().crack(subjects=[0, 1])
    groups = dict(subjgroup=['all'] * egg.n_subjects, listgroup=['all'] * egg.n_lists)
    serial = egg.analyze('fingerprint', parallel=False, **groups).data
    par = egg.analyze('fingerprint', parallel=True, n_jobs=2, **groups).data
    assert serial.shape == (1, len(egg.feature_names))
    assert np.array_equal(serial.values.astype(float), par.values.astype(float),
                          equal_nan=True)
    direct_serial = fingerprint_helper(egg, features=egg.feature_names, parallel=False)
    direct_par = fingerprint_helper(egg, features=egg.feature_names, parallel=True, n_jobs=2)
    assert np.array_equal(direct_serial, direct_par, equal_nan=True)
    assert np.allclose(direct_serial, serial.values[0], equal_nan=True)


@pytest.mark.parametrize('analysis', ['fingerprint', 'temporal'])
def test_parallel_permutations_identical_to_serial(analysis):
    egg = quail.load_example_data().crack(subjects=[0, 1], lists=[0, 1, 2])
    for groups in (dict(), dict(subjgroup=['all'] * 2, listgroup=['all'] * 3)):
        np.random.seed(7)
        serial = egg.analyze(analysis, permute=True, n_perms=20, parallel=False, **groups).data
        np.random.seed(7)
        again = egg.analyze(analysis, permute=True, n_perms=20, parallel=False, **groups).data
        np.random.seed(7)
        par = egg.analyze(analysis, permute=True, n_perms=20, parallel=True, n_jobs=2, **groups).data
        values = serial.values.astype(float)
        assert np.array_equal(values, again.values.astype(float), equal_nan=True)
        assert np.array_equal(values, par.values.astype(float), equal_nan=True)
        assert np.nanmin(values) >= 0 and np.nanmax(values) <= 1


@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'pfr', 'lagcrp', 'temporal'])
def test_parallel_other_analyses_identical_to_serial(analysis):
    egg = quail.load_example_data().crack(subjects=[0, 1])
    serial = egg.analyze(analysis, parallel=False).data
    par = egg.analyze(analysis, parallel=True, n_jobs=2).data
    assert serial.index.equals(par.index)
    assert np.array_equal(serial.values.astype(float), par.values.astype(float),
                          equal_nan=True)


def test_parallel_does_not_need_pathos():
    import importlib.util
    import quail.analysis.analysis as mod
    import inspect
    assert 'pathos' not in inspect.getsource(mod)
    assert importlib.util.find_spec('joblib') is not None
