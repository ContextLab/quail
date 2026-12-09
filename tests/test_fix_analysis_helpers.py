"""Regression tests for grouping, distance and helper fixes (release 0.3.0)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

import quail
from quail import Egg
from quail.analysis.recmat import recall_matrix
from quail.distance import dist_funcs, correlation, euclidean, match
from quail.helpers import default_dist_funcs, list2pd

# two subjects, three lists of four items.  Accuracy per list:
#   subject 0: 2/4, 1/4, 4/4      subject 1: 1/4, 3/4, 2/4
PRES = [[['a', 'b', 'c', 'd'], ['e', 'f', 'g', 'h'], ['i', 'j', 'k', 'l']],
        [['a', 'b', 'c', 'd'], ['e', 'f', 'g', 'h'], ['i', 'j', 'k', 'l']]]
REC = [[['a', 'b'], ['e'], ['i', 'j', 'k', 'l']],
       [['a'], ['e', 'f', 'g'], ['i', 'j']]]


def _acc(fegg, subj, lst):
    return float(fegg.data.loc[(subj, lst)].iloc[0])


# ---- item 1: flat and nested listgroup / subjgroup ------------------------

@pytest.mark.parametrize('labels', [[1, 1, 2], ['early', 'early', 'late']])
@pytest.mark.parametrize('on_egg', [True, False])
def test_flat_listgroup(labels, on_egg):
    if on_egg:
        fegg = Egg(pres=PRES, rec=REC, listgroup=labels).analyze('accuracy')
    else:
        fegg = Egg(pres=PRES, rec=REC).analyze('accuracy', listgroup=labels)
    first, last = labels[0], labels[2]
    assert fegg.data.shape == (4, 1)
    assert _acc(fegg, 0, first) == pytest.approx(0.375)   # mean(2/4, 1/4)
    assert _acc(fegg, 0, last) == pytest.approx(1.0)
    assert _acc(fegg, 1, first) == pytest.approx(0.5)     # mean(1/4, 3/4)
    assert _acc(fegg, 1, last) == pytest.approx(0.5)


@pytest.mark.parametrize('on_egg', [True, False])
def test_nested_listgroup_per_subject(on_egg):
    labels = [[1, 1, 2], [1, 2, 2]]
    if on_egg:
        fegg = Egg(pres=PRES, rec=REC, listgroup=labels).analyze('accuracy')
    else:
        fegg = Egg(pres=PRES, rec=REC).analyze('accuracy', listgroup=labels)
    assert fegg.data.shape == (4, 1)
    assert _acc(fegg, 0, 1) == pytest.approx(0.375)   # mean(2/4, 1/4)
    assert _acc(fegg, 0, 2) == pytest.approx(1.0)
    assert _acc(fegg, 1, 1) == pytest.approx(0.25)
    assert _acc(fegg, 1, 2) == pytest.approx(0.625)   # mean(3/4, 2/4)


def test_crack_keeps_flat_listgroup():
    egg = Egg(pres=PRES, rec=REC, listgroup=['early', 'early', 'late'])
    assert egg.crack(lists=[0, 2]).listgroup == ['early', 'late']
    assert egg.crack(subjects=[1], lists=[1]).listgroup == ['early']
    egg = Egg(pres=PRES, rec=REC, listgroup=[1, 1, 2])
    assert egg.crack(lists=[1, 2]).listgroup == [1, 2]


def test_crack_keeps_nested_listgroup():
    egg = Egg(pres=PRES, rec=REC, listgroup=[[1, 1, 2], ['x', 'y', 'z']])
    assert egg.crack(subjects=[1], lists=[1, 2]).listgroup == [['y', 'z']]
    assert egg.crack(lists=[0]).listgroup == [[1], ['x']]


def test_subjgroup_flat():
    fegg = Egg(pres=PRES, rec=REC, subjgroup=['x', 'x']).analyze('accuracy')
    assert fegg.data.shape == (3, 1)
    assert _acc(fegg, 'x', 0) == pytest.approx(0.375)   # mean(2/4, 1/4)
    assert _acc(fegg, 'x', 1) == pytest.approx(0.5)     # mean(1/4, 3/4)
    assert _acc(fegg, 'x', 2) == pytest.approx(0.75)    # mean(4/4, 2/4)
    egg = Egg(pres=PRES, rec=REC, subjgroup=['x', 'y'])
    assert egg.crack(subjects=[1]).subjgroup == ['y']


def test_subjgroup_and_flat_listgroup_together():
    fegg = Egg(pres=PRES, rec=REC).analyze('accuracy', subjgroup=['x', 'x'],
                                           listgroup=['early', 'early', 'late'])
    assert fegg.data.shape == (2, 1)
    # early: mean(2/4, 1/4, 1/4, 3/4); late: mean(4/4, 2/4)
    assert _acc(fegg, 'x', 'early') == pytest.approx(0.4375)
    assert _acc(fegg, 'x', 'late') == pytest.approx(0.75)


def test_conflicting_nested_listgroup_within_subject_group_raises():
    egg = Egg(pres=PRES, rec=REC)
    with pytest.raises(ValueError):
        egg.analyze('accuracy', subjgroup=['x', 'x'],
                    listgroup=[[1, 1, 2], [1, 2, 2]])


def test_analyze_accepts_numpy_groups():
    fegg = Egg(pres=PRES, rec=REC).analyze('accuracy',
                                           listgroup=np.array([1, 1, 2]),
                                           subjgroup=np.array(['x', 'x']))
    assert _acc(fegg, 'x', 1) == pytest.approx(0.4375)
    assert _acc(fegg, 'x', 2) == pytest.approx(0.75)


# ---- item 8: default_dist_funcs -------------------------------------------

def test_default_dist_funcs_numpy_scalars():
    example = {'item': 'a', 'f32': np.float32(1.5), 'i64': np.int64(3),
               'flag': np.bool_(True), 'name': np.str_('x'), 'word': 'cat',
               'vec': np.array([1., 2.]), 'lst': [1, 2.5],
               'f32s': [np.float32(1), np.float32(2)], 'num': 2.0}
    out = default_dist_funcs(None, example)
    assert out == {'f32': 'euclidean', 'i64': 'euclidean', 'flag': 'euclidean',
                   'name': 'match', 'word': 'match', 'vec': 'euclidean',
                   'lst': 'euclidean', 'f32s': 'euclidean', 'num': 'euclidean'}


def test_default_dist_funcs_does_not_mutate_argument():
    mine = {'color': 'match'}
    out = default_dist_funcs(mine, {'item': 'a', 'color': [1, 2], 'size': 3})
    assert mine == {'color': 'match'}
    assert out == {'color': 'match', 'size': 'euclidean'}
    assert out is not mine


def test_egg_with_float32_feature():
    pres = [[[{'item': w, 'size': np.float32(i)} for i, w in enumerate('abcd')]]]
    rec = [[[{'item': w} for w in 'abdc']]]
    mine = {}
    egg = Egg(pres=pres, rec=rec, dist_funcs=mine)
    assert mine == {}
    assert egg.dist_funcs['size'] == 'euclidean'
    # a->b: pool sizes b,c,d at distance 1,2,3 -> closest of 3 -> 2/2
    # b->d: pool c,d at distance 1,2 -> farthest of 2 -> 0/1
    # d->c: pool c only -> a single candidate, no score
    score = egg.analyze('fingerprint', features=['size']).data.values
    assert score == pytest.approx(np.array([[0.5]]))   # was 2.5/3


# ---- item 11: ragged lists without the pandas deprecation warning ---------

def test_ragged_lists_build_without_warning():
    pres = [[['a', 'b'], ['c', 'd', 'e', 'f']], [['g', 'h', 'i'], ['j']]]
    rec = [[['b'], ['c', 'd', 'e']], [[], ['j']]]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        egg = Egg(pres=pres, rec=rec)
        df = list2pd([[['a', 'b'], ['c', 'd', 'e', 'f']], [['g']]])
    assert egg.pres.shape == (4, 4)
    assert egg.rec.shape == (4, 3)
    items = egg.get_pres_items()
    assert items.loc[(0, 0)].tolist()[:2] == ['a', 'b']
    assert items.loc[(0, 0)].isnull().tolist() == [False, False, True, True]
    assert items.loc[(0, 1)].tolist() == ['c', 'd', 'e', 'f']
    assert items.loc[(1, 0)].isnull().tolist() == [False, False, False, True]
    assert items.loc[(1, 1)].isnull().tolist() == [False, True, True, True]
    assert egg.get_rec_items().loc[(1, 0)].isnull().all()
    # list2pd itself: same layout pandas used to produce implicitly
    assert df.shape == (3, 4)
    assert df.index.tolist() == [(0, 0), (0, 1), (1, 0)]
    assert df.loc[(0, 0)].isnull().tolist() == [False, False, True, True]
    assert df.loc[(0, 1)].tolist() == ['c', 'd', 'e', 'f']
    assert df.loc[(1, 0)].isnull().tolist() == [False, True, True, True]


def test_ragged_egg_analyses_without_warning():
    pres = [[['a', 'b'], ['c', 'd', 'e', 'f']]]
    rec = [[['b'], ['c', 'd', 'e']]]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        egg = Egg(pres=pres, rec=rec)
        spc = egg.analyze('spc').data.values
    assert np.allclose(spc, [[0, 1, np.nan, np.nan], [1, 1, 1, 0]],
                       equal_nan=True)


# ---- item 12: distance callables return scalars ---------------------------

def test_distance_functions_return_scalars():
    a, b = [1, 2, 3], [1, 2, 4]
    r = 3 / np.sqrt(2 * 42 / 9)   # worked out by hand
    assert np.ndim(correlation(a, b)) == 0
    assert correlation(a, b) == pytest.approx(1 - r)
    assert correlation(np.array(a), np.array(b)) == pytest.approx(1 - r)
    assert np.ndim(euclidean(a, b)) == 0
    assert euclidean(a, b) == pytest.approx(1.0)
    assert euclidean(3, 7) == pytest.approx(4.0)
    assert np.ndim(match('x', 'y')) == 0
    assert match('x', 'y') == 1 and match('x', 'x') == 0
    assert match([1, 2], [1, 2]) == 0 and match([1, 2], [1, 3]) == 1


@pytest.mark.parametrize('name', sorted(dist_funcs))
def test_distance_functions_in_cdist_without_warning(name):
    x = np.array([[1., 2., 3.], [1., 2., 4.], [3., 1., 0.]])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        d = cdist(x, x, dist_funcs[name])
    assert d.shape == (3, 3)
    assert np.allclose(np.diag(d), 0)
    if name == 'correlation':
        assert np.allclose(d, cdist(x, x, 'correlation'))
    elif name == 'euclidean':
        assert np.allclose(d, cdist(x, x, 'euclidean'))
    else:
        assert np.array_equal(d, 1 - np.eye(3))


def test_fingerprint_with_correlation_dist_func_no_warning():
    vecs = {'a': [1., 2., 3.], 'b': [1., 2., 4.], 'c': [3., 1., 0.], 'd': [0., 5., 1.]}
    pres = [[[{'item': k, 'vec': v} for k, v in vecs.items()]]]
    rec = [[[{'item': k} for k in 'abcd']]]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        egg = Egg(pres=pres, rec=rec, dist_funcs={'vec': 'correlation'})
        score = egg.analyze('fingerprint', features=['vec']).data.values
    # independent computation of the same rank score with scipy's own metric
    d = cdist(np.array(list(vecs.values())), np.array(list(vecs.values())), 'correlation')
    ranks = []
    for step, (cur, nxt) in enumerate([(0, 1), (1, 2), (2, 3)]):
        pool = [k for k in range(4) if k > step]
        if len(pool) < 2:
            continue   # a single candidate: no score
        # percentile rank (no ties here): the proportion of the other
        # candidates that are farther than the next item
        ranks.append(sum(d[cur, k] > d[cur, nxt] for k in pool) / (len(pool) - 1))
    assert score == pytest.approx(np.array([[np.mean(ranks)]]))


# ---- item 10: recall_matrix raises a real exception -----------------------

def test_recall_matrix_without_features_raises_value_error():
    index = pd.MultiIndex.from_tuples([(0, 0)], names=['Subject', 'List'])
    pres = pd.DataFrame([[{'item': 'a'}, {'item': 'b'}]], index=index)
    rec = pd.DataFrame([[{'item': 'b'}, {'item': 'a'}]], index=index)
    egg = Egg(pres=pres, rec=rec)
    for how in ('best', 'smooth'):
        with pytest.raises(ValueError, match='No features'):
            recall_matrix(egg, match=how)


def test_recall_matrix_exact_codes_match_docstring():
    # positions are 1-indexed; an intrusion is NaN in place; padding is NaN
    egg = Egg(pres=[[['a', 'b', 'c'], ['d', 'e', 'f']]],
              rec=[[['c', 'zzz', 'a'], ['e']]])
    recmat = recall_matrix(egg, match='exact')
    assert np.allclose(recmat, [[3, np.nan, 1], [2, np.nan, np.nan]],
                       equal_nan=True)
