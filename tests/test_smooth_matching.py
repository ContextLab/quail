"""
Smooth matching (match='smooth'): every recalled item matches every presented
item of its list with a weight proportional to their similarity.

The definitions are in quail/analysis/smooth.py.  The tests use real eggs
(built here or the example data) and real analyses; nothing is mocked.
"""
import numpy as np
import pytest

import quail
from quail import Egg
from quail.analysis.recmat import recall_matrix
from quail.analysis.smooth import (smooth_weights, list_weights,
                                   smooth_lagcrp, smooth_spc, smooth_pnr)

LN2 = np.log(2)
ANALYSES = ['accuracy', 'spc', 'pfr', 'pnr', 'lagcrp']


def values(egg, analysis, **kwargs):
    return egg.analyze(analysis, **kwargs).data.values


def vector_egg(pres_vectors, rec_vectors, feature='v'):
    """One subject, one list; every item carries one vector feature"""
    pres = [[[{'item': 'p%d' % i, feature: list(v)}
              for i, v in enumerate(pres_vectors)]]]
    rec = [[[{'item': 'r%d' % i, feature: list(v)}
             for i, v in enumerate(rec_vectors)]]]
    return Egg(pres=pres, rec=rec)


def scalar_egg(pres_values, rec_values, feature='x'):
    pres = [[[{'item': 'p%d' % i, feature: float(v)}
              for i, v in enumerate(pres_values)]]]
    rec = [[[{'item': 'r%d' % i, feature: float(v)}
             for i, v in enumerate(rec_values)]]]
    return Egg(pres=pres, rec=rec, dist_funcs={feature: 'euclidean'})


def reference_lagcrp(W, width):
    """
    The smooth lag-CRP written as plain loops over the definition in the
    docstring of quail.analysis.smooth.smooth_lagcrp (an independent
    implementation to compare the vectorized one with).
    """
    W = np.asarray(W, dtype=float)
    n_rec, n = W.shape
    numerator = np.zeros(2 * width + 1)
    denominator = np.zeros(2 * width + 1)

    def mass(r, p):
        return min(1.0, sum(W[s, p] for s in range(r)))

    def new(r, p):
        return W[r, p] * (1 - mass(r, p))

    for r in range(n_rec - 1):
        for p in range(n):
            for q in range(n):
                if p == q:
                    continue
                numerator[q - p + width] += new(r, p) * new(r + 1, q)
                possible = 0.0
                for q0 in range(n):
                    if q0 == p:
                        continue
                    avail = 1.0 if q0 == q else 1 - mass(r + 1, q)
                    possible += new(r + 1, q0) * avail
                denominator[q - p + width] += new(r, p) * possible
    crp = np.full(2 * width + 1, np.nan)
    ok = denominator > 1e-12
    crp[ok] = numerator[ok] / denominator[ok]
    return crp


# 1. weights ------------------------------------------------------------------

# Three presented items with the feature vectors e1, e2, e3 of R^4 and two
# recalled items, [2, 1, 0, 0] and [0, 1, 2, 0].
E = np.eye(4)[:3]
REC = [[2, 1, 0, 0], [0, 1, 2, 0]]


def test_weights_cosine_by_hand():
    # cos([2,1,0,0], e1) = 2/sqrt(5), e2: 1/sqrt(5), e3: 0
    # -> normalized: [2/3, 1/3, 0]; the second recall mirrors it
    egg = vector_egg(E, REC)
    W = smooth_weights(egg, features=['v'], similarity='cosine')
    assert len(W) == 1
    np.testing.assert_allclose(W[0], [[2/3, 1/3, 0], [0, 1/3, 2/3]], atol=1e-12)


def test_weights_correlation_by_hand_and_clipping():
    # r = [2, 1, 0, 0] has mean 3/4: centered [5/4, 1/4, -3/4, -3/4].
    # e_i centered is e_i - 1/4, so r_centered . e_i_centered = r_centered[i]:
    # 5/4, 1/4, -3/4.  All e_i have the same norm, so the correlations are
    # proportional to [5, 1, -3]: the negative one is clipped to 0 and the
    # weights are [5/6, 1/6, 0].
    egg = vector_egg(E, REC)
    W = smooth_weights(egg, features=['v'], similarity='correlation')[0]
    np.testing.assert_allclose(W, [[5/6, 1/6, 0], [0, 1/6, 5/6]], atol=1e-12)
    # the similarity itself is negative there
    r = np.corrcoef([2, 1, 0, 0], E[2])[0, 1]
    assert r < -0.5
    # the default similarity follows the distance: correlation distance ->
    # correlation similarity, cosine distance -> cosine similarity
    for how in ['correlation', quail.distance.correlation, {'v': 'correlation'}]:
        default = smooth_weights(egg, features=['v'], distance=how)[0]
        np.testing.assert_array_equal(default, W)
    default = smooth_weights(egg, features=['v'], distance='cosine')[0]
    np.testing.assert_allclose(default, [[2/3, 1/3, 0], [0, 1/3, 2/3]], atol=1e-12)
    egg.dist_funcs['v'] = 'correlation'
    np.testing.assert_array_equal(smooth_weights(egg, features=['v'])[0], W)
    # any other distance -> exp(-tau * distance); 'v' is euclidean here
    egg.dist_funcs['v'] = 'euclidean'
    np.testing.assert_array_equal(
        smooth_weights(egg, features=['v'])[0],
        smooth_weights(egg, features=['v'], similarity='exp')[0])
    np.testing.assert_array_equal(
        smooth_weights(egg, features=['v'], distance='cityblock', tau=2.0)[0],
        smooth_weights(egg, features=['v'], similarity='exp',
                       distance='cityblock', tau=2.0)[0])


def test_clipping_without_it_the_weights_would_differ():
    # recalled [1, 1, 0]: correlation with e1 and e2 is 1/2, with e3 it is -1.
    # Clipped: [1/2, 1/2, 0] -> W = [1/2, 1/2, 0].  (Normalizing the raw
    # values would divide by 1/2 + 1/2 - 1 = 0.)
    egg = vector_egg(np.eye(3), [[1, 1, 0]])
    W = smooth_weights(egg, features=['v'], similarity='correlation')[0]
    np.testing.assert_allclose(W, [[.5, .5, 0]], atol=1e-12)
    assert (W >= 0).all()


@pytest.mark.parametrize('tau, expected', [
    # presented x = 0, ln 2, ln 4; recalled x = 0 and x = ln 4
    # tau = 1: exp(-d) = [1, 1/2, 1/4] -> sum 7/4 -> [4, 2, 1] / 7
    (1.0, [[4/7, 2/7, 1/7], [1/7, 2/7, 4/7]]),
    # tau = 2: exp(-2 d) = [1, 1/4, 1/16] -> sum 21/16 -> [16, 4, 1] / 21
    (2.0, [[16/21, 4/21, 1/21], [1/21, 4/21, 16/21]]),
])
def test_weights_exp_by_hand(tau, expected):
    egg = scalar_egg([0, LN2, 2 * LN2], [0, 2 * LN2])
    W = smooth_weights(egg, features=['x'], similarity='exp', tau=tau)[0]
    np.testing.assert_allclose(W, expected, atol=1e-12)
    # 'exp' is the default for a euclidean feature, and tau=None is
    # 30 / median distance: the six distances are 0, ln 2, 2 ln 2 (twice
    # each), so the median is ln 2
    np.testing.assert_allclose(
        smooth_weights(egg, features=['x'])[0],
        smooth_weights(egg, features=['x'], similarity='exp', tau=30 / LN2)[0],
        rtol=1e-12, atol=1e-300)


def test_exp_uses_the_distance_argument_and_egg_dist_funcs():
    # cityblock distance between [0, 0] and [ln 2, ln 2] is 2 ln 2 -> 1/4;
    # euclidean is sqrt(2) ln 2
    egg = vector_egg([[0, 0], [LN2, LN2]], [[0, 0]])
    W = smooth_weights(egg, features=['v'], similarity='exp', distance='cityblock',
                       tau=1.0)[0]
    np.testing.assert_allclose(W, [[4/5, 1/5]], atol=1e-12)
    W = smooth_weights(egg, features=['v'], similarity='exp', tau=1.0)[0]
    s = np.exp(-np.sqrt(2) * LN2)
    np.testing.assert_allclose(W, [[1 / (1 + s), s / (1 + s)]], atol=1e-12)
    # a distance function of the egg is used when distance is not given
    egg.dist_funcs['v'] = 'cityblock'
    W = smooth_weights(egg, features=['v'], similarity='exp', tau=1.0)[0]
    np.testing.assert_allclose(W, [[4/5, 1/5]], atol=1e-12)
    np.testing.assert_allclose(
        values(egg, 'spc', match='smooth', similarity='exp', tau=1.0, features=['v']),
        [[4/5, 1/5]], atol=1e-12)


def test_callable_similarity_gets_matrices_and_returns_a_matrix():
    seen = {}

    def dot(a, b):
        seen['shapes'] = (a.shape, b.shape)
        return a @ b.T

    egg = vector_egg(E, REC)
    W = smooth_weights(egg, features=['v'], similarity=dot)[0]
    assert seen['shapes'] == ((2, 4), (3, 4))
    # dot products [2, 1, 0] and [0, 1, 2]
    np.testing.assert_allclose(W, [[2/3, 1/3, 0], [0, 1/3, 2/3]], atol=1e-12)
    with pytest.raises(ValueError, match='shape'):
        smooth_weights(egg, features=['v'], similarity=lambda a, b: 1.0)


def test_several_features_average_the_clipped_similarities():
    # feature u: cosines [1, 0]; feature v: cosines [0.6, 0.8]
    # mean over features: [0.8, 0.4] -> W = [2/3, 1/3]
    pres = [[[{'item': 'a', 'u': [1, 0], 'v': [3, 4]},
              {'item': 'b', 'u': [0, 1], 'v': [4, 3]}]]]
    rec = [[[{'item': 'r', 'u': [1, 0], 'v': [1, 0]},
             # no value for u: only v counts, cosines [0.8, 0.6] -> [4/7, 3/7]
             {'item': 's', 'v': [0, 5]}]]]
    egg = Egg(pres=pres, rec=rec)
    W = smooth_weights(egg, features=['u', 'v'], similarity='cosine')[0]
    np.testing.assert_allclose(W, [[2/3, 1/3], [4/7, 3/7]], atol=1e-12)
    # one feature at a time
    W = smooth_weights(egg, features='v', similarity='cosine')[0]
    np.testing.assert_allclose(W, [[3/7, 4/7], [4/7, 3/7]], atol=1e-12)
    # the 'temporal' feature quail adds is NaN for a recalled item that was
    # not presented, so the default features give the same as ['u', 'v']
    by_default = smooth_weights(egg, similarity='cosine')[0]
    np.testing.assert_allclose(by_default, [[2/3, 1/3], [4/7, 3/7]], atol=1e-12)


def test_recalled_item_similar_to_nothing_has_zero_weights():
    # [0, 0, 0] has no direction (cosine undefined); [-1, -1, -1] has
    # negative cosines with every presented item
    egg = vector_egg(np.eye(3), [[0, 0, 0], [-1, -1, -1], [0, 1, 0]])
    W = smooth_weights(egg, features=['v'], similarity='cosine')[0]
    np.testing.assert_allclose(W, [[0, 0, 0], [0, 0, 0], [0, 1, 0]], atol=1e-12)
    # it stays in its place in the recall sequence and contributes nothing
    np.testing.assert_allclose(
        values(egg, 'spc', match='smooth', similarity='cosine', features=['v']),
        [[0, 1, 0]], atol=1e-12)
    np.testing.assert_allclose(
        values(egg, 'pfr', match='smooth', similarity='cosine', features=['v']),
        [[0, 0, 0]], atol=1e-12)
    np.testing.assert_allclose(
        values(egg, 'pnr', position=2, match='smooth', similarity='cosine',
               features=['v']), [[0, 1, 0]], atol=1e-12)


@pytest.mark.parametrize('kwargs', [
    dict(), dict(distance='correlation'), dict(distance='cosine'),
    dict(similarity='correlation'), dict(similarity='cosine'),
    dict(similarity='exp'), dict(similarity='exp', tau=25.0),
    dict(similarity='exp', tau=1e6),
    dict(similarity='exp', distance='correlation'),
])
def test_weight_rows_sum_to_one_on_the_naturalistic_data(kwargs):
    egg = quail.load_example_data('naturalistic')
    weights = smooth_weights(egg, features=['topics'], **kwargs)
    assert len(weights) == egg.pres.shape[0]
    n_recalls = 0
    for W in weights:
        assert W.shape[1] == egg.list_length
        assert (W >= 0).all() and np.isfinite(W).all()
        np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-9)
        n_recalls += len(W)
    assert n_recalls > 100


def test_recall_matrix_smooth_holds_the_weights():
    egg = vector_egg(E, REC)
    recmat = recall_matrix(egg, match='smooth', features=['v'], similarity='cosine')
    # lists x recall positions x presentation positions
    assert recmat.shape == (1, 2, 3)
    np.testing.assert_allclose(recmat[0], [[2/3, 1/3, 0], [0, 1/3, 2/3]], atol=1e-12)
    # unused recall positions and positions past the end of a list are NaN
    pres = [[[{'item': 'a', 'v': [1, 0]}, {'item': 'b', 'v': [0, 1]}],
             [{'item': 'c', 'v': [1, 0]}]]]
    rec = [[[{'item': 'b', 'v': [0, 1]}],
            [{'item': 'c', 'v': [1, 0]}, {'item': 'z', 'v': [2, 0]}]]]
    egg = Egg(pres=pres, rec=rec)
    recmat = recall_matrix(egg, match='smooth', features=['v'], similarity='cosine')
    np.testing.assert_allclose(
        recmat, [[[0, 1], [np.nan, np.nan]], [[1, np.nan], [1, np.nan]]],
        atol=1e-12, equal_nan=True)
    # the short list: its spc is NaN past its end, its one item was recalled
    # twice (weights 1 + 1, capped at 1)
    np.testing.assert_allclose(
        values(egg, 'spc', match='smooth', features=['v'], similarity='cosine'),
        [[0, 1], [1, np.nan]], atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        values(egg, 'accuracy', match='smooth', features=['v'], similarity='cosine'),
        [[.5], [1]], atol=1e-12)


# 2. hand-computed analyses -----------------------------------------------------
#
# In every case below there are three presented items and two recalled items
# with the weights W = [[a, b, c], [c, b, a]] (worked out in the tests above).
#
#   spc[p]   = min(1, W[0, p] + W[1, p])
#   accuracy = mean(spc)
#   pfr      = W[0],  pnr(position=1) = W[1],  pnr(position=2) = 0 (no recall)
#   lagcrp   : with new_0 = W[0], m_1 = W[0], new_1 = W[1] * (1 - W[0]),
#              T = sum(new_1), free = 1 - W[0]:
#                actual[p, q]   = new_0[p] * new_1[q]
#                possible[p, q] = new_0[p] * (new_1[q]
#                                 + (T - new_1[p] - new_1[q]) * free[q])
#              and the value at lag q - p is sum(actual) / sum(possible).
#
# cosine, W = [[2/3, 1/3, 0], [0, 1/3, 2/3]]:
#   spc = [2/3, 2/3, 2/3], accuracy = 2/3
#   new_1 = [0, 1/3 * 2/3, 2/3 * 1] = [0, 2/9, 6/9], T = 8/9, free = [1/3, 2/3, 1]
#   actual   (0,1) = 2/3 * 2/9 = 4/27     (0,2) = 2/3 * 6/9 = 12/27
#            (1,0) = 0                    (1,2) = 1/3 * 6/9 = 6/27
#   possible (0,1) = 2/3 * (2/9 + (8/9 - 0 - 2/9) * 2/3) = 2/3 * 6/9 = 12/27
#            (0,2) = 2/3 * (6/9 + (8/9 - 0 - 6/9) * 1)   = 2/3 * 8/9 = 16/27
#            (1,0) = 1/3 * (0 + (8/9 - 2/9 - 0) * 1/3)   = 1/3 * 2/9 = 2/27
#            (1,2) = 1/3 * (6/9 + (8/9 - 2/9 - 6/9) * 1) = 1/3 * 6/9 = 6/27
#   (the third item has new_0 = 0, so nothing starts from it)
#   lag -2: 0/0 = NaN   lag -1: 0 / 2 = 0
#   lag +1: (4 + 6) / (12 + 6) = 5/9      lag +2: 12/16 = 3/4
#
# correlation, W = [[5/6, 1/6, 0], [0, 1/6, 5/6]]:
#   spc = [5/6, 1/3, 5/6], accuracy = 2/3
#   new_1 = [0, 1/6 * 5/6, 5/6] = [0, 5/36, 30/36], T = 35/36, free = [1/6, 5/6, 1]
#   actual   (0,1) = 5/6 * 5/36 = 25/216   (0,2) = 5/6 * 30/36 = 150/216
#            (1,0) = 0                     (1,2) = 1/6 * 30/36 = 30/216
#   possible (0,1) = 5/6 * (5/36 + 30/36 * 5/6) = 5/6 * 30/36 = 150/216
#            (0,2) = 5/6 * (30/36 + 5/36)       = 5/6 * 35/36 = 175/216
#            (1,0) = 1/6 * (0 + 30/36 * 1/6)    = 1/6 * 5/36  = 5/216
#            (1,2) = 1/6 * (30/36 + 0)          = 30/216
#   lag -1: 0 / 5 = 0   lag +1: (25 + 30) / (150 + 30) = 11/36
#   lag +2: 150/175 = 6/7
#
# exp, tau = 1, W = [[4/7, 2/7, 1/7], [1/7, 2/7, 4/7]]:
#   spc = [5/7, 4/7, 5/7], accuracy = 2/3
#   new_1 = [1/7 * 3/7, 2/7 * 5/7, 4/7 * 6/7] = [3, 10, 24] / 49, T = 37/49,
#   free = [3, 5, 6] / 7
#   actual, in units of 1/343 (= 7/2401):
#            (0,1) = 4 * 10 = 40   (0,2) = 4 * 24 = 96   (1,0) = 2 * 3 = 6
#            (1,2) = 2 * 24 = 48   (2,0) = 1 * 3 = 3     (2,1) = 1 * 10 = 10
#   possible, in units of 1/2401:
#            (0,1) = 4 * (70 + (37 - 3 - 10) * 5)   = 4 * 190 = 760
#            (0,2) = 4 * (168 + (37 - 3 - 24) * 6)  = 4 * 228 = 912
#            (1,0) = 2 * (21 + (37 - 10 - 3) * 3)   = 2 * 93  = 186
#            (1,2) = 2 * (168 + (37 - 10 - 24) * 6) = 2 * 186 = 372
#            (2,0) = 1 * (21 + (37 - 24 - 3) * 3)   = 51
#            (2,1) = 1 * (70 + (37 - 24 - 10) * 5)  = 85
#   lag -2: 7 * 3 / 51 = 7/17             lag -1: 7 * (6 + 10) / (186 + 85) = 112/271
#   lag +1: 7 * (40 + 48) / (760 + 372) = 154/283      lag +2: 7 * 96 / 912 = 14/19
#
# exp, tau = 2, W = [[16, 4, 1], [1, 4, 16]] / 21:
#   spc = [17/21, 8/21, 17/21], accuracy = 42/63 = 2/3
#   new_1 = [1 * 5, 4 * 17, 16 * 20] / 441 = [5, 68, 320] / 441, T = 393/441,
#   free = [5, 17, 20] / 21
#   actual, in units of 1/9261 (= 21/194481):
#            (0,1) = 16 * 68 = 1088   (0,2) = 16 * 320 = 5120   (1,0) = 4 * 5 = 20
#            (1,2) = 4 * 320 = 1280   (2,0) = 5                 (2,1) = 68
#   possible, in units of 1/194481:
#            (0,1) = 16 * (68 * 21 + (393 - 5 - 68) * 17)   = 16 * 6868 = 109888
#            (0,2) = 16 * (320 * 21 + (393 - 5 - 320) * 20) = 16 * 8080 = 129280
#            (1,0) = 4 * (5 * 21 + (393 - 68 - 5) * 5)      = 4 * 1705  = 6820
#            (1,2) = 4 * (320 * 21 + (393 - 68 - 320) * 20) = 4 * 6820  = 27280
#            (2,0) = 5 * 21 + (393 - 320 - 5) * 5           = 445
#            (2,1) = 68 * 21 + (393 - 320 - 68) * 17        = 1513
#   lag -2: 21 * 5 / 445 = 21/89          lag -1: 21 * (20 + 68) / (6820 + 1513) = 1848/8333
#   lag +1: 21 * (1088 + 1280) / (109888 + 27280) = 49728/137168
#   lag +2: 21 * 5120 / 129280 = 107520/129280
NAN = np.nan
HAND_CASES = {
    'cosine': dict(
        egg=lambda: vector_egg(E, REC),
        kwargs=dict(features=['v'], similarity='cosine'),
        W=[[2/3, 1/3, 0], [0, 1/3, 2/3]],
        spc=[2/3, 2/3, 2/3], accuracy=2/3,
        lagcrp=[NAN, NAN, 0, NAN, 5/9, 3/4, NAN]),
    'correlation': dict(
        egg=lambda: vector_egg(E, REC),
        kwargs=dict(features=['v'], similarity='correlation'),
        W=[[5/6, 1/6, 0], [0, 1/6, 5/6]],
        spc=[5/6, 1/3, 5/6], accuracy=2/3,
        lagcrp=[NAN, NAN, 0, NAN, 11/36, 6/7, NAN]),
    'exp, tau=1': dict(
        egg=lambda: scalar_egg([0, LN2, 2 * LN2], [0, 2 * LN2]),
        kwargs=dict(features=['x'], similarity='exp', tau=1.0),
        W=[[4/7, 2/7, 1/7], [1/7, 2/7, 4/7]],
        spc=[5/7, 4/7, 5/7], accuracy=2/3,
        lagcrp=[NAN, 7/17, 112/271, NAN, 154/283, 14/19, NAN]),
    'exp, tau=2': dict(
        egg=lambda: scalar_egg([0, LN2, 2 * LN2], [0, 2 * LN2]),
        kwargs=dict(features=['x'], similarity='exp', tau=2.0),
        W=[[16/21, 4/21, 1/21], [1/21, 4/21, 16/21]],
        spc=[17/21, 8/21, 17/21], accuracy=2/3,
        lagcrp=[NAN, 21/89, 1848/8333, NAN, 49728/137168, 107520/129280, NAN]),
}


@pytest.mark.parametrize('name', list(HAND_CASES))
def test_analyses_by_hand(name):
    case = HAND_CASES[name]
    egg, kw = case['egg'](), dict(match='smooth', **case['kwargs'])
    W = np.array(case['W'])
    np.testing.assert_allclose(values(egg, 'spc', **kw), [case['spc']], atol=1e-12)
    np.testing.assert_allclose(values(egg, 'accuracy', **kw), [[case['accuracy']]],
                               atol=1e-12)
    # accuracy by position group: the mean of the spc over the group
    np.testing.assert_allclose(
        values(egg, 'accuracy', posgroup=['ends', 'middle', 'ends'], **kw),
        [[(case['spc'][0] + case['spc'][2]) / 2, case['spc'][1]]], atol=1e-12)
    np.testing.assert_allclose(values(egg, 'pfr', **kw), [W[0]], atol=1e-12)
    np.testing.assert_allclose(values(egg, 'pnr', position=0, **kw), [W[0]], atol=1e-12)
    np.testing.assert_allclose(values(egg, 'pnr', position=1, **kw), [W[1]], atol=1e-12)
    # there is no third recall
    np.testing.assert_allclose(values(egg, 'pnr', position=2, **kw), [[0, 0, 0]],
                               atol=1e-12)
    fegg = egg.analyze('lagcrp', **kw)
    assert list(fegg.data.columns) == [-3, -2, -1, 0, 1, 2, 3]
    np.testing.assert_allclose(fegg.data.values, [case['lagcrp']], atol=1e-12,
                               equal_nan=True)
    # ts keeps the middle lags
    np.testing.assert_allclose(values(egg, 'lagcrp', ts=1, **kw),
                               [case['lagcrp'][2:5]], atol=1e-12, equal_nan=True)
    # the plain-loop implementation of the definition agrees
    np.testing.assert_allclose(reference_lagcrp(W, 3), case['lagcrp'], atol=1e-12,
                               equal_nan=True)


def test_lagcrp_agrees_with_the_definition_written_as_loops():
    rng = np.random.RandomState(4)
    for n_rec, n in [(1, 4), (2, 2), (5, 4), (7, 6), (9, 5)]:
        W = rng.rand(n_rec, n) ** 3
        W[rng.rand(n_rec, n) < .2] = 0
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        if n_rec > 2:
            W[1] = 0  # a recall that matches nothing
        fast, slow = smooth_lagcrp(W, n + 1), reference_lagcrp(W, n + 1)
        np.testing.assert_allclose(fast, slow, atol=1e-12, equal_nan=True)
        finite = fast[~np.isnan(fast)]
        assert ((finite >= 0) & (finite <= 1 + 1e-12)).all()
        assert np.isnan(fast[n + 1]) and np.isnan(fast[0]) and np.isnan(fast[-1])


# 3. one-hot weights give the exact-matching results ----------------------------

def one_hot_egg(seed, n_subjects=3, n_lists=4, list_length=7, dim=None,
                repeats_and_intrusions=False):
    """
    Lists of items whose feature 'v' is a one-hot vector of their own, so
    that every similarity metric gives the weight 1 to the presented item a
    recalled item is and 0 to the others.  Recalls are a random subset in a
    random order.  With repeats_and_intrusions, some items are recalled
    twice and some recalled items were not presented (their vector is all
    zeros: no similarity to anything).
    """
    rng = np.random.RandomState(seed)
    dim = dim or list_length
    pres, rec = [], []
    for s in range(n_subjects):
        pres.append([])
        rec.append([])
        for l in range(n_lists):
            items = [{'item': 'w%d_%d_%d' % (s, l, i),
                      'v': np.eye(dim)[i].tolist()} for i in range(list_length)]
            n_rec = rng.randint(1, list_length + 1)
            order = rng.permutation(list_length)[:n_rec].tolist()
            recalls = [dict(items[i]) for i in order]
            if repeats_and_intrusions:
                for _ in range(2):
                    at = rng.randint(0, len(recalls) + 1)
                    recalls.insert(at, dict(items[rng.choice(order)]))
                    at = rng.randint(0, len(recalls) + 1)
                    recalls.insert(at, {'item': 'intruder%d' % at,
                                        'v': [0.0] * dim})
            pres[-1].append(items)
            rec[-1].append(recalls)
    return Egg(pres=pres, rec=rec)


def scale(a, b):
    """A similarity function: scaled dot products of the rows"""
    return 3 * a @ b.T


ONE_HOT_SIMILARITIES = [
    dict(similarity='cosine'),
    dict(similarity='exp', tau=50.0),   # exp(-50 sqrt(2)) < 1e-30
    dict(similarity='exp', tau=40.0, distance='cityblock'),
    dict(similarity=scale),
]


@pytest.mark.parametrize('kwargs', ONE_HOT_SIMILARITIES + [
    dict(tau=50.0), dict(distance='cosine'), dict(distance='correlation'),
    dict(similarity='correlation')])
@pytest.mark.parametrize('seed', [0, 1])
def test_one_hot_weights_equal_exact_matching(kwargs, seed):
    egg = one_hot_egg(seed)
    for W in smooth_weights(egg, features=['v'], **kwargs):
        assert set(np.round(W, 12).ravel().tolist()) <= {0.0, 1.0}
        np.testing.assert_allclose(W.sum(axis=1), 1, atol=1e-12)
    smooth = dict(match='smooth', features=['v'], **kwargs)
    L = egg.list_length
    cases = [('accuracy', {}), ('spc', {}), ('pfr', {}), ('lagcrp', {}),
             ('lagcrp', dict(ts=3)),
             ('accuracy', dict(posgroup=['early'] * 2 + ['late'] * (L - 2)))]
    cases += [('pnr', dict(position=n)) for n in range(L)]
    for analysis, extra in cases:
        exact = egg.analyze(analysis, **extra).data
        got = egg.analyze(analysis, **extra, **smooth).data
        assert list(got.columns) == list(exact.columns)
        assert got.index.equals(exact.index)
        np.testing.assert_allclose(got.values, exact.values, rtol=0, atol=1e-9,
                                   equal_nan=True, err_msg=analysis)
    # also when lists and subjects are averaged
    for analysis in ANALYSES:
        groups = dict(listgroup=['all'] * egg.n_lists, subjgroup=['all'] * egg.n_subjects)
        np.testing.assert_allclose(
            values(egg, analysis, **groups, **smooth),
            values(egg, analysis, **groups), rtol=0, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize('kwargs', ONE_HOT_SIMILARITIES)
@pytest.mark.parametrize('seed', [2, 3])
def test_one_hot_with_repeats_and_intrusions_equals_exact_matching(kwargs, seed):
    """
    A repeated recall has the weight 1 on an item that was already recalled,
    and an intrusion (a vector of zeros) is similar to nothing: the smooth
    analyses treat both as the exact ones do.  (With the 'exp' similarity a
    vector of zeros is at the same distance from every presented item, so
    there it is not an intrusion; it is left out for 'exp' below.)
    """
    egg = one_hot_egg(seed, repeats_and_intrusions=True)
    if kwargs.get('similarity') == 'exp':
        rec = [[[cell for cell in row if quail.helpers.has_item(cell)
                 and not cell['item'].startswith('intruder')]
                for row in egg.rec.loc[s].values] for s in range(egg.n_subjects)]
        pres = [[list(row) for row in egg.pres.loc[s].values]
                for s in range(egg.n_subjects)]
        egg = Egg(pres=pres, rec=rec)
    smooth = dict(match='smooth', features=['v'], **kwargs)
    cases = [('accuracy', {}), ('spc', {}), ('pfr', {}), ('lagcrp', {})]
    cases += [('pnr', dict(position=n)) for n in range(egg.rec.shape[1])]
    for analysis, extra in cases:
        exact = values(egg, analysis, **extra)
        got = values(egg, analysis, **extra, **smooth)
        np.testing.assert_allclose(got, exact, rtol=0, atol=1e-9, equal_nan=True,
                                   err_msg=analysis)
    assert np.nanmax(values(egg, 'lagcrp')) > 0


def test_one_hot_with_lists_of_different_lengths():
    v = np.eye(4).tolist()
    pres = [[[{'item': 'a', 'v': v[0]}, {'item': 'b', 'v': v[1]},
              {'item': 'c', 'v': v[2]}, {'item': 'd', 'v': v[3]}],
             [{'item': 'e', 'v': v[0]}, {'item': 'f', 'v': v[1]}]]]
    rec = [[[{'item': 'c', 'v': v[2]}, {'item': 'd', 'v': v[3]},
             {'item': 'a', 'v': v[0]}],
            [{'item': 'f', 'v': v[1]}, {'item': 'e', 'v': v[0]}]]]
    egg = Egg(pres=pres, rec=rec)
    for analysis in ANALYSES:
        exact = values(egg, analysis)
        got = values(egg, analysis, match='smooth', features=['v'], similarity='cosine')
        np.testing.assert_allclose(got, exact, atol=1e-9, equal_nan=True)
    # the short list has NaN past its end
    spc = values(egg, 'spc', match='smooth', features=['v'], similarity='cosine')
    np.testing.assert_allclose(spc, [[1, 0, 1, 1], [1, 1, np.nan, np.nan]],
                               equal_nan=True)


# 4. 'exp' with a large tau approaches 'best' matching ---------------------------

@pytest.mark.parametrize('analysis, extra', [
    ('accuracy', {}), ('spc', {}), ('pfr', {}), ('pnr', dict(position=3)),
    ('lagcrp', {})])
def test_exp_with_large_tau_approaches_best_matching(analysis, extra):
    """
    As tau grows, exp(-tau * distance) puts all the weight on the nearest
    presented item, which is the item 'best' matching selects.  On the
    naturalistic example data (topic vectors, euclidean distance) the
    difference from 'best' matching shrinks as tau grows and is below 1e-6
    at tau = 1e6.
    """
    egg = quail.load_example_data('naturalistic')
    kw = dict(features=['topics'], distance='euclidean', **extra)
    best = values(egg, analysis, match='best', **kw)

    def gap(tau):
        smooth = values(egg, analysis, match='smooth', similarity='exp', tau=tau, **kw)
        assert np.array_equal(np.isnan(smooth), np.isnan(best)) or tau < 1e6
        both = ~np.isnan(smooth) & ~np.isnan(best)
        return np.max(np.abs(smooth[both] - best[both]))

    gaps = [gap(tau) for tau in (1.0, 100.0, 1e4, 1e6)]
    assert gaps[0] > 0.05          # tau = 1 is far from best matching
    assert gaps[1] < gaps[0]
    assert gaps[2] <= gaps[1]
    assert gaps[3] < 1e-6


# 5. errors -------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ANALYSES)
def test_no_features_raises(analysis):
    egg = Egg(pres=[[['cat', 'dog', 'bat']]], rec=[[['bat', 'cat']]])
    with pytest.raises(ValueError, match='no features'):
        egg.analyze(analysis, match='smooth')
    with pytest.raises(ValueError, match='no features'):
        egg.analyze(analysis, match='smooth', similarity='exp', tau=2.0)


@pytest.mark.parametrize('analysis', ANALYSES)
@pytest.mark.parametrize('similarity', ['pearson', 'euclidean', '', 3, ['cosine']])
def test_bad_similarity_raises(analysis, similarity):
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match='similarity not recognized'):
        egg.analyze(analysis, match='smooth', similarity=similarity)


@pytest.mark.parametrize('analysis', ANALYSES)
@pytest.mark.parametrize('tau', [0, -1.0, float('nan'), float('inf'), 'fast', True])
def test_bad_tau_raises(analysis, tau):
    egg = scalar_egg([0, 1, 2], [0, 2])
    with pytest.raises(ValueError, match='tau must be None or a positive number'):
        egg.analyze(analysis, match='smooth', similarity='exp', tau=tau)


def test_bad_arguments_raise_in_the_core_too():
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match='similarity not recognized'):
        smooth_weights(egg, similarity='nearest')
    with pytest.raises(ValueError, match='tau must be None or a positive number'):
        smooth_weights(egg, similarity='exp', tau=0)
    with pytest.raises(ValueError, match='tau must be None or a positive number'):
        list_weights([], [], ['v'], tau=-2)


@pytest.mark.parametrize('similarity', ['correlation', 'cosine'])
def test_vector_similarity_on_a_feature_of_single_numbers_raises(similarity):
    egg = scalar_egg([0, 1, 2], [0, 2])
    with pytest.raises(ValueError, match='compares vectors of numbers'):
        egg.analyze('spc', match='smooth', similarity=similarity, features=['x'])
    # text
    auto = quail.load_example_data('automatic').crack(subjects=[0], lists=[0])
    with pytest.raises(ValueError, match='compares vectors of numbers'):
        auto.analyze('spc', match='smooth', similarity=similarity, features=['category'])


@pytest.mark.parametrize('match', ['exact', 'best'])
def test_similarity_without_smooth_matching_raises(match):
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match="only used with match='smooth'"):
        egg.analyze('spc', match=match, similarity='cosine', features=['v'])


@pytest.mark.parametrize('analysis', ['fingerprint', 'temporal', 'precision',
                                      'distinctiveness', 'custom'])
def test_analyses_without_smooth_matching_raise(analysis):
    egg = quail.load_example_data('naturalistic').crack(subjects=[0])
    kwargs = dict(analysis_function=lambda e: 1.0) if analysis == 'custom' else {}
    with pytest.raises(ValueError, match="match='smooth' is"):
        egg.analyze(analysis, match='smooth', **kwargs)
    # the same analysis runs with exact matching
    assert egg.analyze(analysis, **kwargs).data.shape[0] == 1


def test_a_function_as_analysis_does_not_accept_smooth_matching():
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match="match='smooth' is"):
        egg.analyze(lambda e: 1.0, match='smooth')


# 6. the example data, end to end ------------------------------------------------

SIMILARITIES = [dict(), dict(similarity='correlation'), dict(similarity='cosine'),
                dict(similarity='exp'), dict(similarity='exp', tau=30.0)]


@pytest.fixture(scope='module')
def naturalistic():
    return quail.load_example_data('naturalistic')


@pytest.mark.parametrize('kwargs', SIMILARITIES)
def test_naturalistic_end_to_end(naturalistic, kwargs):
    egg = naturalistic
    kw = dict(match='smooth', features=['topics'], **kwargs)
    n, L = egg.pres.shape[0], egg.list_length

    spc = egg.analyze('spc', **kw).data
    assert spc.shape == (n, L)
    assert np.isfinite(spc.values).all()
    assert (spc.values >= 0).all() and (spc.values <= 1).all()
    assert spc.values.std() > 0

    acc = egg.analyze('accuracy', **kw).data
    assert acc.shape == (n, 1)
    np.testing.assert_allclose(acc.values[:, 0], spc.values.mean(axis=1), atol=1e-12)

    groups = ['first'] * 10 + ['rest'] * (L - 10)
    by_group = egg.analyze('accuracy', posgroup=groups, **kw).data
    assert list(by_group.columns) == ['first', 'rest']
    np.testing.assert_allclose(by_group['first'].values,
                               spc.values[:, :10].mean(axis=1), atol=1e-12)

    pfr = egg.analyze('pfr', **kw).data
    assert pfr.shape == (n, L)
    assert (pfr.values >= 0).all() and (pfr.values <= 1).all()
    # every subject has a first recall: its weights sum to 1
    np.testing.assert_allclose(pfr.values.sum(axis=1), 1, atol=1e-9)

    total = np.zeros((n, L))
    for position in range(egg.rec.shape[1]):
        pnr = egg.analyze('pnr', position=position, **kw).data.values
        assert (pnr >= 0).all() and (pnr <= 1).all()
        sums = pnr.sum(axis=1)
        # 1 for a list with a recall at this output position, else 0
        assert np.all(np.isclose(sums, 1, atol=1e-9) | np.isclose(sums, 0, atol=1e-9))
        total += pnr
    # the spc is the sum of the pnr over output positions, capped at 1
    np.testing.assert_allclose(np.minimum(1, total), spc.values, atol=1e-9)

    crp = egg.analyze('lagcrp', **kw).data
    assert list(crp.columns) == list(range(-L, L + 1))
    assert crp.shape == (n, 2 * L + 1)
    assert np.isnan(crp[0].values).all()
    assert np.isnan(crp[-L].values).all() and np.isnan(crp[L].values).all()
    inner = crp.values[~np.isnan(crp.values)]
    assert len(inner) > n * L
    assert (inner >= 0).all() and (inner <= 1).all()
    # ts selects the middle columns
    short = egg.analyze('lagcrp', ts=5, **kw).data
    assert list(short.columns) == list(range(-5, 6))
    np.testing.assert_array_equal(short.values, crp.loc[:, -5:5].values)

    # a list of analyses, and averaging over subjects
    both = egg.analyze(['spc', 'pfr'], **kw)
    np.testing.assert_array_equal(both[0].data.values, spc.values)
    np.testing.assert_array_equal(both[1].data.values, pfr.values)
    mean = egg.analyze('spc', subjgroup=['all'] * egg.n_subjects, **kw).data
    np.testing.assert_allclose(mean.values[0], spc.values.mean(axis=0), atol=1e-12)


def test_naturalistic_similarities_differ(naturalistic):
    kw = dict(match='smooth', features=['topics'])
    results = [values(naturalistic, 'spc', **kw, **kwargs) for kwargs in SIMILARITIES]
    # the egg's distance for 'topics' is 'correlation' (the Sherlock paper's
    # distance): None is the correlation similarity
    assert naturalistic.dist_funcs['topics'] == 'correlation'
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(
        values(naturalistic, 'spc', distance='correlation', **kw), results[1])
    np.testing.assert_array_equal(
        values(naturalistic, 'spc', distance='cosine', **kw), results[2])
    for i in range(1, len(results)):
        for j in range(i + 1, len(results)):
            assert not np.allclose(results[i], results[j])
    # with a similarity given by name, the distance matters only for 'exp'
    a = values(naturalistic, 'spc', similarity='exp', distance='cityblock', **kw)
    assert not np.allclose(a, results[3])
    b = values(naturalistic, 'spc', similarity='correlation', distance='cityblock', **kw)
    np.testing.assert_array_equal(b, results[1])


def test_automatic_data_with_a_numeric_feature():
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1])
    kw = dict(match='smooth', features=['wordLength'])
    spc = values(egg, 'spc', **kw)
    assert np.isfinite(spc).all() and (spc >= 0).all() and (spc <= 1).all()
    # 'exp' is what None means for a feature with the euclidean distance
    np.testing.assert_array_equal(spc, values(egg, 'spc', similarity='exp', **kw))
    assert not np.allclose(spc, values(egg, 'spc', similarity='exp', tau=5.0, **kw))
    crp = values(egg, 'lagcrp', **kw)
    inner = crp[~np.isnan(crp)]
    assert len(inner) > 0 and (inner >= 0).all() and (inner <= 1).all()
    # all the features of the egg (text features use exp(-tau * 'match'
    # distance); recalled items that were not presented lack some features)
    for analysis in ANALYSES:
        result = values(egg, analysis, match='smooth')
        finite = result[~np.isnan(result)]
        assert (finite >= 0).all() and (finite <= 1 + 1e-12).all()
        assert np.isfinite(result).all() or analysis == 'lagcrp'


def test_module_functions_on_small_weights():
    W = np.array([[1., 0, 0], [0, 0, 1.], [0, 0, 1.]])
    # item 3 recalled twice counts once; a list of 3 in an egg of width 4
    np.testing.assert_allclose(smooth_spc(W, 4), [1, 0, 1, np.nan], equal_nan=True)
    np.testing.assert_allclose(smooth_pnr(W, 1, 4), [0, 0, 1, np.nan], equal_nan=True)
    np.testing.assert_allclose(smooth_pnr(W, 7, 4), [0, 0, 0, np.nan], equal_nan=True)
    # one transition counts (1 -> 3, lag +2); item 2 was also possible (lag +1)
    crp = smooth_lagcrp(W, 3)
    np.testing.assert_allclose(crp, [np.nan, np.nan, np.nan, np.nan, 0, 1, np.nan],
                               equal_nan=True)


# 7. tau=None: the rate scaled to the data ---------------------------------------

def _scaled_egg(egg, feature, factor):
    """A copy of egg with every value of a numeric feature multiplied by factor"""
    def scale_cell(cell):
        if isinstance(cell, dict) and feature in cell:
            cell = dict(cell)
            cell[feature] = (np.asarray(cell[feature], dtype=float) * factor).tolist()
        return cell
    pres = [[[scale_cell(c) for c in row] for row in egg.pres.loc[s].values]
            for s in egg.pres.index.levels[0]]
    rec = [[[scale_cell(c) for c in row] for row in egg.rec.loc[s].values]
           for s in egg.rec.index.levels[0]]
    return Egg(pres=pres, rec=rec, dist_funcs=dict(egg.dist_funcs))


@pytest.mark.parametrize('distance', ['euclidean', 'cityblock'])
def test_default_tau_does_not_depend_on_the_units(naturalistic, distance):
    egg = naturalistic.crack(subjects=[0, 1, 2])
    big = _scaled_egg(egg, 'topics', 10.0)
    kw = dict(match='smooth', features=['topics'], distance=distance)
    for a, b in zip(smooth_weights(egg, features=['topics'], distance=distance),
                    smooth_weights(big, features=['topics'], distance=distance)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        assert a.max() > 0.2      # not uniform
    for analysis in ANALYSES:
        np.testing.assert_allclose(values(egg, analysis, **kw), values(big, analysis, **kw),
                                   rtol=0, atol=1e-9, equal_nan=True)
    # an explicit tau is used as given: the result changes with the units
    small_tau = dict(kw, similarity='exp', tau=1.0)
    assert not np.allclose(values(egg, 'spc', **small_tau), values(big, 'spc', **small_tau))


def test_default_tau_on_a_feature_of_single_numbers_does_not_depend_on_the_units():
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1])
    big = _scaled_egg(egg, 'wordLength', 10.0)
    for analysis in ANALYSES:
        a = values(egg, analysis, match='smooth', features=['wordLength'])
        b = values(big, analysis, match='smooth', features=['wordLength'])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, equal_nan=True)


def test_default_tau_is_30_over_the_median_distance_of_each_list():
    # two lists with different distance scales; tau=None uses each list's own
    # median: list 0 distances 0, 1, 2, 2, 1, 0 -> median 1;
    # list 1 distances 0, 4, 4, 8, 0, 8 ... (x 4) -> median 4
    pres = [[[{'item': i, 'x': x} for i, x in enumerate([0, 1, 2])],
             [{'item': i, 'x': x} for i, x in enumerate([0, 4, 8])]]]
    rec = [[[{'item': 0, 'x': 0}, {'item': 2, 'x': 2}],
            [{'item': 0, 'x': 0}, {'item': 2, 'x': 8}]]]
    egg = Egg(pres=pres, rec=rec)
    W = smooth_weights(egg, features=['x'])
    e = np.exp(-30.0)
    expected = np.array([[1, e, e * e], [e * e, e, 1]]) / (1 + e + e * e)
    np.testing.assert_allclose(W[0], expected, rtol=1e-12)
    np.testing.assert_allclose(W[1], expected, rtol=1e-12)
    np.testing.assert_allclose(
        W[0], list_weights(pres[0][0], rec[0][0], ['x'], similarity='exp', tau=30.0),
        rtol=1e-12)


def test_default_tau_when_the_median_distance_is_zero():
    # distances 0, 0, 0, 2 -> median 0 -> median of the positive ones (2):
    # tau = 15, weights exp(-15 * [0, 0, 0, 2])
    W = list_weights([{'item': i, 'x': x} for i, x in enumerate([1, 1, 1, 3])],
                     [{'item': 0, 'x': 1}], ['x'])
    e = np.exp(-30.0)
    np.testing.assert_allclose(W, [[1, 1, 1, e]] / (3 + e), rtol=1e-12)
    # all the items identical on the feature: uniform weights, no division by 0
    with np.errstate(all='raise'):
        W = list_weights([{'item': i, 'x': 5} for i in range(4)],
                         [{'item': 0, 'x': 5}, {'item': 1, 'x': 5}], ['x'])
    np.testing.assert_allclose(W, np.full((2, 4), 0.25), atol=1e-15)
    # with a second feature, the identical one adds a constant similarity
    pres = [{'item': i, 'x': 5, 'y': y} for i, y in enumerate([0, 1, 2])]
    rec = [{'item': 0, 'x': 5, 'y': 0}]
    W = list_weights(pres, rec, ['x', 'y'])
    s = (1 + np.exp(-30.0 * np.array([0, 1, 2]))) / 2
    np.testing.assert_allclose(W, [s / s.sum()], rtol=1e-12)


@pytest.mark.parametrize('similarity', ['correlation', 'cosine', scale])
def test_tau_with_a_similarity_that_does_not_use_it_raises(similarity):
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match="tau is the rate of the 'exp' similarity"):
        egg.analyze('spc', match='smooth', features=['v'], similarity=similarity, tau=2.0)
    with pytest.raises(ValueError, match="tau is the rate of the 'exp' similarity"):
        smooth_weights(egg, features=['v'], similarity=similarity, tau=2.0)
    # tau=None is accepted
    egg.analyze('spc', match='smooth', features=['v'], similarity=similarity)


def test_tau_with_a_derived_similarity_that_does_not_use_it_is_ignored():
    egg = vector_egg(E, REC)
    kw = dict(match='smooth', features=['v'], distance='correlation')
    np.testing.assert_array_equal(values(egg, 'lagcrp', tau=2.0, **kw),
                                  values(egg, 'lagcrp', **kw))


@pytest.mark.parametrize('match', ['exact', 'best'])
def test_tau_without_smooth_matching_raises(match):
    egg = vector_egg(E, REC)
    with pytest.raises(ValueError, match="tau is only used with match='smooth'"):
        egg.analyze('spc', match=match, tau=2.0, features=['v'])
