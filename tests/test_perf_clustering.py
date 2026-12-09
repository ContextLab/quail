"""
The fast clustering code gives exactly the results of the straightforward one.

quail/analysis/clustering.py computes distance matrices without one Python
call per pair of items, and scores all the shuffled recall orders of the
permutation correction at once. The reference implementation in this file is
the straightforward version (one cdist call with quail's Python distance
functions, one recall sequence at a time). Clustering scores are ranks of
distances, and the corrected scores count exact ties, so the comparisons are
exact (not within a tolerance) wherever possible.
"""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import quail
from tests.conftest import hosted_subset, murdock_subset
from quail.distance import dist_funcs as distdict
from quail.analysis import clustering
from quail.analysis.clustering import (_clustering_score, _clustering_scores,
                                       _list_weights, _pairwise_distances,
                                       _valid_cells)


# reference implementation ----------------------------------------------------

def ref_feature_matrix(cells, feature):
    f = np.array([cell[feature] for cell in cells])
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    return f


def ref_match_exact(pres_items, rec_items):
    return [pres_items.index(item) if item in pres_items else -1
            for item in rec_items]


def ref_match_best(p, rec_cells, feature, metric):
    if len(rec_cells) == 0:
        return []
    matchmat = cdist(ref_feature_matrix(rec_cells, feature), p, metric)
    usable = ~np.isnan(matchmat).all(axis=1)
    return [int(np.nanargmin(row)) for row in matchmat[usable]]


def ref_clustering_score(distmat, r_idxs):
    seen = np.zeros(distmat.shape[0], dtype=bool)
    ranks = []
    for i in range(len(r_idxs) - 1):
        c_idx, n_idx = r_idxs[i], r_idxs[i + 1]
        if c_idx < 0:
            continue
        c_is_new = not seen[c_idx]
        seen[c_idx] = True
        if not c_is_new or n_idx < 0 or seen[n_idx]:
            continue
        dists = distmat[c_idx]
        dists_filt = dists[~seen]
        if len(dists_filt) < 2:
            continue   # a single candidate: no score (NaN), left out
        n_greater = np.sum(dists_filt > dists[n_idx])
        n_equal = np.sum(dists_filt == dists[n_idx])
        # percentile rank (Polyn, Norman & Kahana, 2009), ties count one half
        ranks.append((n_greater + (n_equal - 1) / 2.0) / (len(dists_filt) - 1))
    if len(ranks) == 0:
        return np.nan
    return float(np.mean(ranks))


def ref_list_weights(pres_cells, rec_cells, features, dist_funcs, permute,
                     n_perms, match, seed=None):
    if len(rec_cells) < 2:
        return np.full(len(features), np.nan)
    rng = np.random.RandomState(seed) if permute else None
    weights = np.full(len(features), np.nan)
    for fdx, feature in enumerate(features):
        cells = [cell for cell in pres_cells if feature in cell]
        if len(cells) == 0:
            continue
        metric = distdict[dist_funcs[feature]]
        p = ref_feature_matrix(cells, feature)
        distmat = cdist(p, p, metric)
        if match == 'exact':
            r_idxs = ref_match_exact([cell['item'] for cell in cells],
                                     [cell['item'] for cell in rec_cells])
        else:
            r_idxs = ref_match_best(p, [cell for cell in rec_cells if feature in cell],
                                    feature, metric)
        real = ref_clustering_score(distmat, r_idxs)
        if not permute or np.isnan(real):
            weights[fdx] = real
            continue
        perms = np.array([ref_clustering_score(distmat, rng.permutation(r_idxs))
                          for _ in range(n_perms)])
        perms = perms[~np.isnan(perms)]
        if len(perms) > 0:
            weights[fdx] = (np.sum(perms < real) + 0.5 * np.sum(perms == real)) / len(perms)
    return weights


def both(egg, features, permute=False, n_perms=0, match='exact', seed0=1000):
    """Fast and reference scores (lists x features) of every list of an egg"""
    fast, ref = [], []
    for i, idx in enumerate(egg.pres.index.tolist()):
        pres = _valid_cells(egg.pres.loc[idx].values)
        rec = _valid_cells(egg.rec.loc[idx].values)
        fast.append(_list_weights(pres, rec, features, egg.dist_funcs, distdict,
                                  permute, n_perms, match, seed0 + i))
        ref.append(ref_list_weights(pres, rec, features, egg.dist_funcs,
                                    permute, n_perms, match, seed0 + i))
    return np.array(fast, dtype=float), np.array(ref, dtype=float)


@pytest.fixture(scope='module')
def automatic():
    return quail.load_example_data('automatic')


@pytest.fixture(scope='module')
def naturalistic():
    return quail.load_example_data('naturalistic')


# whole analyses on real data -------------------------------------------------

def test_fingerprint_and_temporal_automatic_all_subjects(automatic):
    features = list(automatic.dist_funcs.keys())
    assert 'temporal' in features and len(features) == 7
    fast, ref = both(automatic, features)
    assert fast.shape == (240, 7)
    assert np.isfinite(ref).sum() > 1500
    np.testing.assert_array_equal(fast, ref)

    # the public analyses return these numbers
    fp = automatic.analyze('fingerprint').data
    np.testing.assert_allclose(fp[features].values.astype(float), ref,
                               rtol=0, atol=1e-12, equal_nan=True)
    temporal = automatic.analyze('temporal').data.values.astype(float)
    np.testing.assert_allclose(temporal[:, 0], ref[:, features.index('temporal')],
                               rtol=0, atol=1e-12, equal_nan=True)


def test_permuted_fingerprint_same_shuffles_automatic(automatic):
    egg = automatic.crack(subjects=[0, 1, 2])
    features = list(egg.dist_funcs.keys())
    fast, ref = both(egg, features, permute=True, n_perms=200)
    assert fast.shape == (24, 7)
    # identical, not just close: the same shuffles are drawn in the same order
    np.testing.assert_array_equal(fast, ref)
    assert len(np.unique(ref[np.isfinite(ref)])) > 50


def test_permuted_analysis_is_reproducible_and_parallel_safe(automatic):
    egg = automatic.crack(subjects=[0, 1, 2])
    np.random.seed(42)
    serial = egg.analyze('fingerprint', permute=True, n_perms=50).data.values.astype(float)
    np.random.seed(42)
    again = egg.analyze('fingerprint', permute=True, n_perms=50).data.values.astype(float)
    np.random.seed(42)
    par = egg.analyze('fingerprint', permute=True, n_perms=50,
                      parallel=True).data.values.astype(float)
    np.testing.assert_array_equal(serial, again)
    np.testing.assert_array_equal(serial, par)


def test_best_match_naturalistic(naturalistic):
    features = list(naturalistic.dist_funcs.keys())
    assert naturalistic.pres.values[0][0]['topics'].shape == (100,)
    fast, ref = both(naturalistic, features, match='best')
    assert fast.shape == (17, 2) and np.isfinite(ref).all()
    np.testing.assert_array_equal(fast, ref)
    public = naturalistic.analyze('fingerprint', match='best').data
    np.testing.assert_allclose(public[features].values.astype(float), ref,
                               rtol=0, atol=1e-12)


def test_best_match_naturalistic_permuted(naturalistic):
    egg = naturalistic.crack(subjects=[0, 1, 2])
    fast, ref = both(egg, list(egg.dist_funcs.keys()), permute=True,
                     n_perms=60, match='best')
    np.testing.assert_array_equal(fast, ref)


def test_temporal_murdock_three_subjects():
    # one subject each of the hosted Murdock (1962) conditions with lists of
    # 10, 20 and 40 words (test subset of 'Murd62a')
    egg = murdock_subset().crack(subjects=[0, 4, 10])
    fast, ref = both(egg, ['temporal'])
    assert fast.shape[0] == len(egg.pres) and np.isfinite(ref).sum() > 100
    np.testing.assert_array_equal(fast, ref)
    public = egg.analyze('temporal').data.values.astype(float)
    np.testing.assert_allclose(public[:, 0], ref[:, 0], rtol=0, atol=1e-12,
                               equal_nan=True)
    # permuted, on a few lists (lists of 10 to 40 items, of several lengths)
    few = murdock_subset().crack(subjects=[0, 2, 4, 6, 8, 10], lists=[0])
    fast, ref = both(few, ['temporal'], permute=True, n_perms=40)
    np.testing.assert_array_equal(fast, ref)


def test_temporal_and_task_polyn_permuted():
    # hosted PolyEtal09b (test subset): intrusions, repeats, and a second
    # feature (the encoding task) next to 'temporal'
    few = hosted_subset('PolyEtal09b').crack(subjects=[0], lists=[0, 1, 2, 3, 4, 5])
    fast, ref = both(few, ['temporal', 'task'], permute=True, n_perms=40)
    assert np.isfinite(ref).sum() > 6
    np.testing.assert_array_equal(fast, ref)


# distance matrices -----------------------------------------------------------

def _columns(egg, feature, row=0, cells='pres'):
    source = egg.pres if cells == 'pres' else egg.rec
    kept = [c for c in _valid_cells(source.values[row]) if feature in c]
    return ref_feature_matrix(kept, feature)


@pytest.mark.parametrize('feature', ['category', 'firstLetter', 'size', 'color',
                                     'location', 'wordLength', 'temporal'])
def test_pairwise_distances_equal_cdist_automatic(automatic, feature):
    """strings, numbers, and list-valued features (color: 3 values, location: 2)"""
    metric = distdict[automatic.dist_funcs[feature]]
    for row in range(0, 240, 16):
        p = _columns(automatic, feature, row)
        r = _columns(automatic, feature, row, 'rec')
        np.testing.assert_array_equal(_pairwise_distances(p, p, metric),
                                      cdist(p, p, metric))
        if len(r):
            np.testing.assert_array_equal(_pairwise_distances(r, p, metric),
                                          cdist(r, p, metric))
    kinds = {'category': 'U', 'wordLength': 'i'}
    if feature in kinds:
        assert p.dtype.kind == kinds[feature]
    if feature == 'color':
        assert p.shape[1] == 3


@pytest.mark.parametrize('name', ['euclidean', 'correlation', 'match'])
def test_pairwise_distances_equal_cdist_topic_vectors(naturalistic, name):
    """100-dimensional features, for each of quail's distance functions"""
    p = _columns(naturalistic, 'topics')[:14]
    r = _columns(naturalistic, 'topics', 0, 'rec')[:9]
    assert p.shape == (14, 100)
    metric = distdict[name]
    for a, b in [(p, p), (r, p)]:
        expected = cdist(a, b, metric)
        np.testing.assert_array_equal(_pairwise_distances(a, b, metric), expected)
    if name != 'match':
        assert len(np.unique(expected.round(8))) > 50


def test_pairwise_distances_special_values():
    a = np.array([[0.0, np.nan], [1.0, 2.0], [1.0, 2.0], [np.inf, 0.0], [3.0, 3.0]])
    for name in ['euclidean', 'correlation', 'match']:
        with np.errstate(invalid='ignore'):
            np.testing.assert_array_equal(_pairwise_distances(a, a, distdict[name]),
                                          cdist(a, a, distdict[name]))
    b = np.array([[True], [False], [True]])
    for name in ['euclidean', 'match']:
        np.testing.assert_array_equal(_pairwise_distances(b, b, distdict[name]),
                                      cdist(b, b, distdict[name]))
    big = np.array([[2**60 + 1], [2**60], [3]], dtype=np.int64)
    np.testing.assert_array_equal(_pairwise_distances(big, big, distdict['euclidean']),
                                  cdist(big, big, distdict['euclidean']))


def test_pairwise_distances_fall_back_to_cdist():
    # a metric that is not one of quail's functions
    def cityblock_twice(u, v):
        return 2 * np.abs(u - v).sum()
    a = np.arange(12.0).reshape(4, 3)
    np.testing.assert_array_equal(_pairwise_distances(a, a, cityblock_twice),
                                  cdist(a, a, cityblock_twice))
    np.testing.assert_array_equal(_pairwise_distances(a, a, 'cityblock'),
                                  cdist(a, a, 'cityblock'))
    # object arrays are left to cdist
    o = np.array([['a'], [1], [None], ['a']], dtype=object)
    np.testing.assert_array_equal(_pairwise_distances(o, o, distdict['match']),
                                  cdist(o, o, distdict['match']))
    assert clustering._match_distances(o, o) is None
    # the same error as cdist for input it cannot compare
    with pytest.raises(ValueError):
        cdist(np.array([['a'], ['b']]), np.array([['a'], ['b']]), distdict['euclidean'])
    with pytest.raises(ValueError):
        _pairwise_distances(np.array([['a'], ['b']]), np.array([['a'], ['b']]),
                            distdict['euclidean'])
    with pytest.raises(ValueError):
        _pairwise_distances(np.zeros((2, 3)), np.zeros((2, 2)), distdict['euclidean'])


# scoring many recall sequences at once ---------------------------------------

def test_clustering_scores_equal_one_at_a_time():
    rng = np.random.RandomState(0)
    for n_items, n_recalls in [(2, 2), (5, 3), (16, 16), (16, 22), (40, 9)]:
        # few distinct distances, so that there are many ties; some missing
        distmat = rng.randint(0, 4, size=(n_items, n_items)).astype(float)
        distmat[rng.rand(n_items, n_items) < 0.05] = np.nan
        # recalls with repeats and intrusions (-1)
        orders = rng.randint(-1, n_items, size=(300, n_recalls))
        expected = np.array([ref_clustering_score(distmat, list(o)) for o in orders])
        np.testing.assert_array_equal(_clustering_scores(distmat, orders), expected)
        np.testing.assert_array_equal(
            np.array([_clustering_score(distmat, list(o)) for o in orders]), expected)
        # permutations of all the items: every transition is scored
        perms = np.array([rng.permutation(n_items) for _ in range(100)])
        expected = np.array([ref_clustering_score(distmat, list(o)) for o in perms])
        np.testing.assert_array_equal(_clustering_scores(distmat, perms), expected)


def test_clustering_scores_degenerate_input():
    distmat = np.zeros((3, 3))
    assert _clustering_scores(distmat, np.zeros((0, 4), dtype=int)).shape == (0,)
    assert np.isnan(_clustering_scores(distmat, np.array([[1], [2]]))).all()
    # nothing but intrusions and repeats: no transition to score
    out = _clustering_scores(distmat, np.array([[-1, -1, -1], [1, 1, 1], [0, 1, 2]]))
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == ref_clustering_score(distmat, [0, 1, 2])
    # all distances equal: 0 -> 1 has candidates 1 2, both tied -> (0 + 1/2) / 1
    # = 0.5; 1 -> 2 has a single candidate (NaN, left out); mean 0.5 (was .875)
    assert out[2] == 0.5


def test_no_permutations_gives_nan(automatic):
    egg = automatic.crack(subjects=[0], lists=[0])
    fast, ref = both(egg, ['category'], permute=True, n_perms=0)
    assert np.isnan(fast).all() and np.isnan(ref).all()
