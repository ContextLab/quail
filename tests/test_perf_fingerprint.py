"""
The fast list-reordering code gives exactly the results of the straightforward
one, and the 'stick' draw (issue #96) samples from the intended distribution.

quail/fingerprint.py keeps the distances between the items of a list as arrays
next to the nested dict of compute_distances_dict, scores all the transitions
and features of a candidate order at once, and builds candidate orders without
creating an Egg for each. The reference implementations in this file are the
straightforward versions (dict lookups, one transition and one feature at a
time, candidates passed through Eggs).
"""
import itertools
import pickle
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.spatial.distance import cdist

import quail
from quail import fingerprint as fpmod
from quail.fingerprint import (Fingerprint, OptimalPresenter, _sample,
                               choice_perm, compute_distances_dict,
                               compute_feature_weights_dict, order_choice,
                               order_stick, rand_perm, stick_perm)
from quail.helpers import parse_egg


# reference implementations ---------------------------------------------------

def ref_feature_weights(pres_list, rec_list, dist_dict, features):
    """The fingerprint of a recall sequence, by nested-dict lookups"""
    weights = {feature: [] for feature in features}
    past_words = []
    for i in range(len(rec_list) - 1):
        c, n = rec_list[i], rec_list[i + 1]
        if c == n and c in pres_list and c not in past_words:
            past_words.append(c)   # an immediate repeat: recalled, not scored
            continue
        if (c in pres_list and n in pres_list) and (c not in past_words and n not in past_words):
            for feature in features:
                c_dist = dist_dict[c][n][feature]
                # candidates: the words not recalled yet, the current one excluded
                dists_filt = [dist_dict[c][j][feature] for j in dist_dict[c]
                              if j not in past_words and j != c]
                # positions of the tied candidates in descending order (missing
                # distances first): the first one is the number of farther ones
                tied = np.where(np.sort(dists_filt)[::-1] == c_dist)[0]
                if len(tied) == 0 or len(dists_filt) < 2:
                    weights[feature].append(np.nan)
                else:
                    # percentile rank (Polyn, Norman & Kahana, 2009)
                    weights[feature].append((tied[0] + (len(tied) - 1) / 2.0)
                                            / (len(dists_filt) - 1))
            past_words.append(c)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return [np.nanmean(weights[feature]) for feature in features]


def ref_sample(rng, counts):
    """The draw of the stick methods, as specified: p = floor(counts) / total"""
    counts = np.nan_to_num(np.asarray(counts, dtype=float), nan=0.0,
                           posinf=0.0, neginf=0.0)
    counts = np.floor(np.clip(counts, 0, None))
    if counts.sum() <= 0:
        return int(rng.choice(len(counts)))
    return int(rng.choice(len(counts), p=counts / counts.sum()))


def ref_stick_indices(pres, dist_dict, strategy, fingerprint, features, alpha, tau, rng):
    weights = np.asarray(fingerprint, dtype=float).ravel()
    if strategy == 'destabilize':
        weights = 1 - weights
    feature_stick = np.power(weights, alpha) * 100
    inds_used = [int(rng.choice(len(pres), 1)[0])]
    for i in range(len(pres) - 1):
        current_word = pres[inds_used[-1]]
        feature_sample = features[ref_sample(rng, feature_stick)]
        inds_left = [ind for ind in range(len(pres)) if ind not in inds_used]
        dists_left = np.array([float(np.squeeze(dist_dict[current_word][pres[ind]][feature_sample]))
                               for ind in inds_left])
        dists_left_max = np.max(dists_left)
        dists_left_norm = dists_left / dists_left_max if dists_left_max > 0 else dists_left
        dists_left_inv = - dists_left_norm - np.min(-dists_left_norm) + .01
        inds_used.append(inds_left[ref_sample(rng, np.power(dists_left_inv, tau) * 100)])
    return inds_used


def ref_choice_indices(pres, dist_dict, fingerprint, features, tau, rng):
    target = np.array(fingerprint, dtype=float, ndmin=2)
    inds_used = [int(rng.choice(len(pres), 1)[0])]
    for i in range(len(pres) - 1):
        inds_left = [ind for ind in range(len(pres)) if ind not in inds_used]
        weights = np.zeros((len(inds_left), len(features)))
        for row, ind in enumerate(inds_left):
            weights[row, :] = ref_feature_weights(list(pres), list(pres[inds_used + [ind]]),
                                                  dist_dict, features)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            dist = cdist(target, weights, 'correlation').ravel()
        inds_used.append(inds_left[ref_sample(rng, dist * tau * 100)])
    return inds_used


def ref_candidate_through_egg(egg, inds_used, dist_dict, features):
    """Fingerprint and order of a candidate, passing it through an Egg"""
    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
    regg = quail.Egg(pres=[list(pres[inds_used])], rec=[list(pres[inds_used])],
                     features=[list(feature_dicts[inds_used])], dist_funcs=dist_funcs)
    egg_pres = list(pres)
    regg_pres = list(parse_egg(regg)[0])
    idx = [egg_pres.index(r) for r in regg_pres]
    return ref_feature_weights(regg_pres, regg_pres, dist_dict, features), idx


def ref_order(egg, fingerprint, features, method, strategy, nperms, alpha=4, tau=1,
              distfun='correlation'):
    """OptimalPresenter.order for the methods that compare candidate orders"""
    dist_dict = dict(compute_distances_dict(egg))
    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
    if method == 'stick':
        return list(pres[ref_stick_indices(pres, dist_dict, strategy, fingerprint,
                                           features, alpha, tau, np.random)])
    seeds = np.random.randint(0, 2**31 - 1, size=nperms)
    results = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        if method == 'permute':
            idx = rng.permutation(len(pres))
            perm = list(pres[idx])
            results.append((ref_feature_weights(perm, perm, dist_dict, features), idx))
        elif method == 'best_stick':
            inds = ref_stick_indices(pres, dist_dict, strategy, fingerprint,
                                     features, alpha, tau, rng)
            results.append(ref_candidate_through_egg(egg, inds, dist_dict, features))
        else:
            inds = ref_choice_indices(pres, dist_dict, fingerprint, features, tau, rng)
            results.append(ref_candidate_through_egg(egg, inds, dist_dict, features))
    weights = np.array([x[0] for x in results], dtype=float)
    orders = np.array([x[1] for x in results])
    dists = cdist(np.array(fingerprint, ndmin=2), weights, distfun)
    pick = np.nanargmin(dists) if strategy == 'stabilize' else np.nanargmax(dists)
    return list(pres[orders[pick, :].astype(int).tolist()])


# fixtures --------------------------------------------------------------------

@pytest.fixture(scope='module')
def egg():
    return quail.load_example_data('automatic')


@pytest.fixture(scope='module')
def subject(egg):
    return egg.crack(subjects=[0])


@pytest.fixture(scope='module')
def one_list(egg):
    return egg.crack(subjects=[0], lists=[0])


@pytest.fixture(scope='module')
def target(subject):
    return Fingerprint(init=subject)


@pytest.fixture(scope='module')
def dist_dict(one_list):
    return compute_distances_dict(one_list)


def _items(e):
    return list(e.get_pres_items().values[0])


def _same(a, b):
    np.testing.assert_array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


# distances -------------------------------------------------------------------

def test_distances_dict_is_a_dict_with_matching_arrays(one_list, dist_dict):
    pres = _items(one_list)
    features = list(one_list.dist_funcs)
    assert isinstance(dist_dict, dict)
    assert list(dist_dict) == pres and list(dist_dict[pres[0]]) == pres
    assert sorted(dist_dict[pres[0]][pres[1]]) == sorted(features)
    for feature in features:
        m = dist_dict.matrix(feature)
        assert m.shape == (16, 16)
        for i, j in itertools.product(range(16), repeat=2):
            assert m[i, j] == float(dist_dict[pres[i]][pres[j]][feature])
    assert dist_dict.stack(features).shape == (7, 16, 16)
    # survives the trip to a worker process (joblib pickles the arguments;
    # the bytes unpickled here were made on the line itself)
    copy = pickle.loads(pickle.dumps(dist_dict))
    assert copy == dist_dict
    np.testing.assert_array_equal(copy.stack(features), dist_dict.stack(features))


# fingerprint of a recall sequence --------------------------------------------

def test_feature_weights_equal_reference_on_orders_of_a_list(one_list, dist_dict):
    pres = _items(one_list)
    features = list(one_list.feature_names)
    plain = dict(dist_dict)     # a plain dict: the loop over the nested dict
    rng = np.random.RandomState(0)
    for _ in range(200):
        order = [pres[i] for i in rng.permutation(16)]
        expected = ref_feature_weights(order, order, plain, features)
        assert np.isfinite(expected).all()
        _same(compute_feature_weights_dict(order, order, [], dist_dict, features=features), expected)
        _same(compute_feature_weights_dict(order, order, [], plain, features=features), expected)


def test_feature_weights_equal_reference_on_messy_recalls(one_list, dist_dict):
    """Partial recalls, repeated recalls, and recalls of items not presented"""
    pres = _items(one_list)
    features = list(one_list.feature_names)
    plain = dict(dist_dict)
    rng = np.random.RandomState(1)
    pool = pres + ['NOT-PRESENTED']
    n_nan = 0
    for _ in range(300):
        rec = [pool[i] for i in rng.randint(0, len(pool), size=rng.randint(2, 20))]
        expected = ref_feature_weights(pres, rec, plain, features)
        n_nan += int(np.isnan(expected).all())
        _same(compute_feature_weights_dict(pres, rec, [], dist_dict, features=features), expected)
        # a subset of the features, in another order
        sub = [features[3], features[0]]
        _same(compute_feature_weights_dict(pres, rec, [], dist_dict, features=sub),
              ref_feature_weights(pres, rec, plain, sub))
    assert 0 < n_nan < 300      # some recall sequences have nothing to score
    # features taken from the feature dicts when none are named
    feature_dicts = list(parse_egg(one_list)[2])
    _same(compute_feature_weights_dict(pres, pres, feature_dicts, dist_dict),
          ref_feature_weights(pres, pres, plain, [f for f in feature_dicts[0] if f != 'item']))


def test_feature_weights_with_missing_distances():
    """A constant vector has no correlation distance: NaN distances and ranks"""
    rng = np.random.RandomState(2)
    words = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    vectors = [list(rng.rand(5)) for _ in words]
    vectors[2] = [1.0] * 5
    vectors[5] = [2.0] * 5
    features = [{'vec': v, 'n': i % 3} for i, v in enumerate(vectors)]
    egg = quail.Egg(pres=[words], rec=[words], features=[features],
                    dist_funcs={'vec': 'correlation', 'n': 'euclidean'})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        dist_dict = compute_distances_dict(egg)
    assert np.isnan(dist_dict['c']['a']['vec'])
    plain = dict(dist_dict)
    names = ['vec', 'n']
    for _ in range(100):
        order = [words[i] for i in rng.permutation(8)]
        expected = ref_feature_weights(order, order, plain, names)
        _same(compute_feature_weights_dict(order, order, [], dist_dict, features=names), expected)


def test_feature_weights_fall_back_for_other_dicts(one_list, dist_dict):
    pres = _items(one_list)
    features = list(one_list.feature_names)
    expected = ref_feature_weights(pres, pres, dict(dist_dict), features)
    # an item that has no distances raises, as with a plain dict
    with pytest.raises(KeyError):
        compute_feature_weights_dict(pres + ['X'], pres + ['X'], [], dist_dict, features=features)
    with pytest.raises(KeyError):
        compute_feature_weights_dict(pres, pres, [], dist_dict, features=['nonsense'])
    # a feature named twice is scored once, as before
    twice = compute_feature_weights_dict(pres, pres, [], dist_dict,
                                         features=[features[0], features[0], features[1]])
    _same(twice, expected[:2])


# candidate orders ------------------------------------------------------------

def test_rand_perm_equals_reference(one_list, dist_dict):
    pres, rec, feature_dicts, dist_funcs = parse_egg(one_list)
    features = list(one_list.feature_names)
    for seed in range(40):
        weights, idx = rand_perm(pres, feature_dicts, dist_dict, dist_funcs,
                                 features=features, seed=seed)
        expected_idx = np.random.RandomState(seed).permutation(16)
        np.testing.assert_array_equal(idx, expected_idx)
        order = list(pres[expected_idx])
        _same(weights, ref_feature_weights(order, order, dict(dist_dict), features))


@pytest.mark.parametrize('strategy', ['stabilize', 'destabilize'])
def test_stick_perm_equals_reference(one_list, target, dist_dict, strategy):
    presenter = OptimalPresenter(strategy=strategy, fingerprint=target)
    pres = parse_egg(one_list)[0]
    for seed in range(25):
        weights, idx = stick_perm(presenter, one_list, dist_dict, strategy,
                                  target.state, features=target.features, seed=seed)
        inds = ref_stick_indices(pres, dict(dist_dict), strategy, target.state,
                                 target.features, 4, 1, np.random.RandomState(seed))
        ref_weights, ref_idx = ref_candidate_through_egg(one_list, inds, dict(dist_dict),
                                                         target.features)
        assert list(idx) == ref_idx == inds
        _same(weights, ref_weights)
        # the same through a plain dict of distances
        w2, idx2 = stick_perm(presenter, one_list, dict(dist_dict), strategy,
                              target.state, features=target.features, seed=seed)
        assert list(idx2) == inds
        _same(w2, ref_weights)


def test_choice_perm_equals_reference(one_list, target, dist_dict):
    presenter = OptimalPresenter(strategy='stabilize', fingerprint=target,
                                 params={'tau': 2})
    pres = parse_egg(one_list)[0]
    for seed in range(4):
        weights, idx = choice_perm(presenter, one_list, dist_dict, target.state,
                                   features=target.features, seed=seed)
        inds = ref_choice_indices(pres, dict(dist_dict), target.state,
                                  target.features, 2, np.random.RandomState(seed))
        ref_weights, ref_idx = ref_candidate_through_egg(one_list, inds, dict(dist_dict),
                                                         target.features)
        assert list(idx) == ref_idx == inds
        _same(weights, ref_weights)


def test_order_functions_return_the_drawn_order(one_list, target, dist_dict):
    presenter = OptimalPresenter(strategy='stabilize', fingerprint=target)
    pres = parse_egg(one_list)[0]
    stick = order_stick(presenter, one_list, dist_dict, 'stabilize', target.state,
                        features=target.features, rng=np.random.RandomState(5))
    inds = ref_stick_indices(pres, dict(dist_dict), 'stabilize', target.state,
                             target.features, 4, 1, np.random.RandomState(5))
    assert _items(stick) == list(pres[inds])
    choice = order_choice(presenter, one_list, dist_dict, target.state,
                          features=target.features, rng=np.random.RandomState(6))
    inds = ref_choice_indices(pres, dict(dist_dict), target.state, target.features,
                              1, np.random.RandomState(6))
    assert _items(choice) == list(pres[inds])


@pytest.mark.parametrize('strategy', ['stabilize', 'destabilize'])
@pytest.mark.parametrize('method,nperms', [('permute', 60), ('stick', 1),
                                           ('best_stick', 12), ('best_choice', 4)])
def test_order_equals_reference(one_list, target, method, nperms, strategy):
    presenter = OptimalPresenter(strategy=strategy, fingerprint=target)
    np.random.seed(123)
    expected = ref_order(one_list, np.asarray(target.state, dtype=float).ravel(),
                         target.features, method, strategy, nperms)
    np.random.seed(123)
    fast = presenter.order(one_list, method=method, nperms=nperms)
    assert _items(fast) == expected
    assert sorted(expected) == sorted(_items(one_list))
    if method != 'stick':
        np.random.seed(123)
        par = presenter.order(one_list, method=method, nperms=nperms, parallel=True)
        assert _items(par) == expected


# orders given by quail before the reordering code was made faster, for
# np.random.seed(123), nperms=6, list 0 of subject 0 of the 'automatic' data
# and the fingerprint of that subject (three of them regenerated when the
# clustering score became the percentile rank of Polyn et al., 2009)
ORDERS_BEFORE = {
    ('permute', 'stabilize'): ['CAULIFLOWER', 'AZALEA', 'BROCCOLI', 'FOUNDATION', 'SAUCER', 'ONION', 'PICKLE', 'CARPET', 'LOG', 'BUTTERCUP', 'STRAINER', 'DAHLIA', 'FLOOR', 'ELEVATOR', 'GRIDDLE', 'DISH'],
    ('permute', 'destabilize'): ['BROCCOLI', 'DAHLIA', 'GRIDDLE', 'CARPET', 'DISH', 'PICKLE', 'ONION', 'SAUCER', 'ELEVATOR', 'FOUNDATION', 'AZALEA', 'STRAINER', 'BUTTERCUP', 'FLOOR', 'LOG', 'CAULIFLOWER'],
    ('stick', 'stabilize'): ['DAHLIA', 'STRAINER', 'GRIDDLE', 'ELEVATOR', 'FLOOR', 'SAUCER', 'ONION', 'PICKLE', 'BUTTERCUP', 'BROCCOLI', 'DISH', 'FOUNDATION', 'CARPET', 'AZALEA', 'LOG', 'CAULIFLOWER'],
    ('stick', 'destabilize'): ['DAHLIA', 'CARPET', 'FOUNDATION', 'ELEVATOR', 'DISH', 'STRAINER', 'PICKLE', 'FLOOR', 'GRIDDLE', 'BROCCOLI', 'ONION', 'BUTTERCUP', 'SAUCER', 'AZALEA', 'CAULIFLOWER', 'LOG'],
    ('best_stick', 'stabilize'): ['DISH', 'AZALEA', 'PICKLE', 'STRAINER', 'SAUCER', 'CAULIFLOWER', 'LOG', 'CARPET', 'FOUNDATION', 'BUTTERCUP', 'BROCCOLI', 'DAHLIA', 'ONION', 'GRIDDLE', 'FLOOR', 'ELEVATOR'],
    ('best_stick', 'destabilize'): ['BUTTERCUP', 'BROCCOLI', 'PICKLE', 'FLOOR', 'AZALEA', 'FOUNDATION', 'STRAINER', 'CARPET', 'GRIDDLE', 'ELEVATOR', 'DISH', 'DAHLIA', 'LOG', 'ONION', 'CAULIFLOWER', 'SAUCER'],
    ('best_choice', 'stabilize'): ['CAULIFLOWER', 'SAUCER', 'BUTTERCUP', 'FOUNDATION', 'STRAINER', 'PICKLE', 'AZALEA', 'BROCCOLI', 'DAHLIA', 'ONION', 'LOG', 'GRIDDLE', 'ELEVATOR', 'FLOOR', 'CARPET', 'DISH'],
    ('best_choice', 'destabilize'): ['STRAINER', 'FLOOR', 'DAHLIA', 'CARPET', 'PICKLE', 'AZALEA', 'SAUCER', 'BUTTERCUP', 'CAULIFLOWER', 'ONION', 'FOUNDATION', 'GRIDDLE', 'LOG', 'ELEVATOR', 'DISH', 'BROCCOLI'],
}


@pytest.mark.parametrize('method,strategy', sorted(ORDERS_BEFORE))
def test_order_unchanged_from_before(one_list, target, method, strategy):
    np.random.seed(123)
    presenter = OptimalPresenter(strategy=strategy, fingerprint=target)
    reordered = presenter.order(one_list, method=method, nperms=6)
    assert _items(reordered) == ORDERS_BEFORE[(method, strategy)]


@pytest.mark.parametrize('method', ['permute', 'stick', 'best_stick', 'best_choice', 'random'])
def test_random_strategy_shuffles_like_before(one_list, target, method):
    np.random.seed(123)
    reordered = OptimalPresenter(strategy='random', fingerprint=target).order(
        one_list, method=method, nperms=6)
    assert sorted(_items(reordered)) == sorted(_items(one_list))
    np.random.seed(123)
    again = OptimalPresenter(strategy='stabilize', fingerprint=target).order(
        one_list, method='random')
    assert _items(again) == _items(reordered)


# the 'stick' draw (issue #96) ------------------------------------------------

def old_stick_draw(rng, counts):
    """quail's original stick: a list with index i repeated int(counts[i]) times"""
    stick = []
    for i, c in enumerate(counts):
        stick += [i] * int(c)
    return stick[rng.choice(len(stick), 1)[0]]


P = np.array([0.1, 0.0, 0.7, 0.2])      # the example of issue #96
N_DRAWS = 200000


def test_sample_follows_the_weights_chi_square():
    rng = np.random.RandomState(96)
    draws = np.array([_sample(rng, P * 100) for _ in range(N_DRAWS)])
    observed = np.bincount(draws, minlength=4)
    assert observed.sum() == N_DRAWS
    assert observed[1] == 0                 # a zero weight is never drawn
    keep = P > 0
    chi2, pvalue = stats.chisquare(observed[keep], N_DRAWS * P[keep])
    assert pvalue > 0.01, (observed, chi2, pvalue)
    np.testing.assert_allclose(observed / N_DRAWS, P, atol=0.005)
    # a wrong distribution is rejected by the same test
    wrong = np.array([0.12, 0.0, 0.68, 0.2])
    assert stats.chisquare(observed[keep], N_DRAWS * wrong[keep])[1] < 1e-6


def test_sample_has_the_distribution_of_the_old_stick():
    counts = np.array([10.9, 0.4, 70.2, 20.0, 3.99])    # units are whole: 10, 0, 70, 20, 3
    expected_p = np.floor(counts) / np.floor(counts).sum()
    rng = np.random.RandomState(1)
    new = np.bincount([_sample(rng, counts) for _ in range(N_DRAWS)], minlength=5)
    rng = np.random.RandomState(2)
    old = np.bincount([old_stick_draw(rng, counts) for _ in range(N_DRAWS)], minlength=5)
    assert new[1] == 0 and old[1] == 0
    keep = expected_p > 0
    assert stats.chisquare(new[keep], N_DRAWS * expected_p[keep])[1] > 0.01
    assert stats.chisquare(old[keep], N_DRAWS * expected_p[keep])[1] > 0.01
    # and the two samples do not differ from each other
    assert stats.chi2_contingency(np.array([new[keep], old[keep]]))[1] > 0.01


def test_sample_is_one_weighted_numpy_choice():
    """For a seed, the draws are those of rng.choice(n, p=p)"""
    a, b = np.random.RandomState(7), np.random.RandomState(7)
    ours = [_sample(a, P * 100) for _ in range(500)]
    numpy_choice = [int(b.choice(4, p=P)) for _ in range(500)]
    assert ours == numpy_choice
    # exactly one draw each time: the generators are still in step
    assert a.rand() == b.rand()


def test_sample_normalises_weights():
    a, b, c = (np.random.RandomState(3) for _ in range(3))
    for _ in range(200):
        x = _sample(a, [10, 0, 70, 20])
        assert x == _sample(b, [30, 0, 210, 60]) == _sample(c, [1000.0, 0.0, 7000.0, 2000.0])
    # weights are whole units of the stick: probabilities (below 1) all round
    # down to 0, which leaves an empty stick and a uniform draw
    rng = np.random.RandomState(4)
    draws = np.bincount([_sample(rng, P) for _ in range(20000)], minlength=4)
    assert stats.chisquare(draws)[1] > 0.01


def test_sample_edge_cases():
    rng = np.random.RandomState(5)
    # zeros are never drawn
    assert set(_sample(rng, [0, 5, 0, 5, 0]) for _ in range(500)) == {1, 3}
    # a single item
    assert _sample(rng, [3.0]) == 0
    assert _sample(rng, [0.0]) == 0
    assert _sample(rng, [np.nan]) == 0
    # NaN, infinite and negative weights count as zero
    assert set(_sample(rng, [np.nan, 2, np.inf, -np.inf, -4, 2]) for _ in range(500)) == {1, 5}
    # no positive weight at all: uniform over every index
    for empty in ([0, 0, 0], [np.nan, np.nan, np.nan], [-1, 0.5, np.nan]):
        draws = np.bincount([_sample(rng, empty) for _ in range(6000)], minlength=3)
        assert stats.chisquare(draws)[1] > 0.001, (empty, draws)
    # nothing to draw from
    with pytest.raises(ValueError):
        _sample(rng, [])
    # the module-level generator works too, and results are plain ints
    np.random.seed(0)
    assert type(_sample(np.random, [1, 2, 3])) is int


@pytest.mark.parametrize('method', ['stick', 'best_stick'])
@pytest.mark.parametrize('strategy', ['stabilize', 'destabilize'])
def test_stick_orders_are_valid_reorderings(one_list, target, method, strategy):
    presenter = OptimalPresenter(strategy=strategy, fingerprint=target)
    seen = set()
    for seed in range(5):
        np.random.seed(seed)
        reordered = presenter.order(one_list, method=method, nperms=5)
        items = _items(reordered)
        assert sorted(items) == sorted(_items(one_list)) and len(items) == 16
        seen.add(tuple(items))
        # the features travel with their items
        feats = {c['item']: c for c in one_list.pres.values[0]}
        for cell in reordered.pres.values[0]:
            assert cell == feats[cell['item']]
    assert len(seen) == 5


def test_stick_with_degenerate_fingerprints(one_list, target):
    """All-zero and NaN fingerprints leave an empty feature stick: still an order"""
    for state in (np.zeros(7), np.full(7, np.nan), np.array([1, 0, 0, 0, 0, 0, np.nan])):
        np.random.seed(0)
        presenter = OptimalPresenter(strategy='stabilize', features=target.features)
        reordered = presenter.order(one_list, method='stick', fingerprint=state)
        assert sorted(_items(reordered)) == sorted(_items(one_list))


def test_module_keeps_public_names():
    for name in ['Fingerprint', 'OptimalPresenter', 'order_stick', 'order_choice',
                 'rand_perm', 'stick_perm', 'choice_perm', 'compute_distances_dict',
                 'compute_feature_weights_dict']:
        assert callable(getattr(fpmod, name))
