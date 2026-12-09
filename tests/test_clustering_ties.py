"""Clustering scores ('fingerprint' and 'temporal' analyses): the percentile rank.

Score of one transition (current -> next), among the n presented items that
have not been recalled yet, the next item included (the candidates):

    score = (n_greater + (n_equal - 1) / 2) / (n - 1)

n_greater: candidates farther from the current item than the next item;
n_equal: candidates at the same distance as the next item, itself included.
The closest choice scores 1, the farthest 0, and 0.5 when every candidate is
tied.  A single candidate (n = 1) gives NaN, left out of the average.  This is
the factor score of Polyn, Norman & Kahana (2009) and 1 - percentile_rank of
psifr (src/psifr/stats.py).
"""
import itertools
import warnings

import numpy as np
import pytest

import quail
from quail import Egg
from quail.analysis.clustering import (_clustering_score, _clustering_scores,
                                       _transition_score, fingerprint_helper)
from quail.fingerprint import compute_distances_dict, compute_feature_weights_dict

LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def _egg(values, rec, feature='color'):
    """One list: item k of LETTERS has values[k] as its feature"""
    pres = [[[{'item': LETTERS[k], feature: v} for k, v in enumerate(values)]]]
    return Egg(pres=pres, rec=[[[{'item': item} for item in rec]]])


def _score(egg, feature='color', **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        result = egg.analyze('fingerprint', features=[feature], **kwargs)
    return float(result.data[feature].values[0])


def _weights(values, rec, feature='color'):
    """compute_feature_weights_dict (quail/fingerprint.py), arrays and loop"""
    egg = _egg(values, rec, feature)
    dist_dict = compute_distances_dict(egg)
    pres = list(LETTERS[:len(values)])
    out = []
    for dists in (dist_dict, dict(dist_dict)):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            out.append(float(compute_feature_weights_dict(pres, list(rec), [], dists,
                                                          features=[feature])[0]))
    return out


# ---- the formula -----------------------------------------------------------

def test_formula_extremes():
    for n in range(2, 40):
        assert float(_transition_score(n - 1, 1, n)) == 1.0     # nearest
        assert float(_transition_score(0, 1, n)) == 0.0         # farthest
        assert float(_transition_score(0, n, n)) == 0.5         # all tied


def test_single_candidate_is_nan():
    assert np.isnan(float(_transition_score(0, 1, 1)))
    scores = _transition_score(np.array([0, 1, 0]), np.array([1, 1, 1]), np.array([1, 2, 2]))
    assert np.isnan(scores[0]) and scores[1] == 1.0 and scores[2] == 0.0


def test_formula_matches_average_rank_percentile():
    # psifr: percentile_rank = (rank - 1) / (n - 1), average ranks of the
    # distances in ascending order; quail's score is 1 - that
    rng = np.random.RandomState(0)
    for _ in range(500):
        n = rng.randint(2, 12)
        dists = rng.randint(0, 4, size=n).astype(float)
        k = rng.randint(n)
        ascending = np.sort(dists)
        rank = np.mean(np.where(ascending == dists[k])[0] + 1)
        expected = 1 - (rank - 1) / (n - 1)
        got = float(_transition_score(np.sum(dists > dists[k]), np.sum(dists == dists[k]), n))
        assert got == pytest.approx(expected, abs=1e-14)


# ---- a feature with the same value for every item scores exactly 0.5 -------

def _recall_orders(n_items):
    items = LETTERS[:n_items]
    rng = np.random.RandomState(n_items)
    shuffled = ''.join(items[i] for i in rng.permutation(n_items))
    return {'forward': items, 'backward': items[::-1], 'shuffled': shuffled,
            'partial': shuffled[:max(2, n_items // 2)],
            'repeat': items[:2] + items[0] + items[2:]}


CONSTANT_CASES = [(n, name, order) for n in (3, 4, 5, 10, 16)
                  for name, order in _recall_orders(n).items()]


@pytest.mark.parametrize('n_items, name, order', CONSTANT_CASES,
                         ids=['%d-%s' % c[:2] for c in CONSTANT_CASES])
def test_constant_feature_scores_exactly_half(n_items, name, order):
    egg = _egg(['red'] * n_items, order)
    assert _score(egg) == 0.5
    assert fingerprint_helper(egg, features=['color'])[0] == 0.5
    assert _weights(['red'] * n_items, order) == [0.5, 0.5]


@pytest.mark.parametrize('n_items, name, order', CONSTANT_CASES,
                         ids=['%d-%s' % c[:2] for c in CONSTANT_CASES])
def test_constant_feature_with_intrusions_scores_exactly_half(n_items, name, order):
    # intrusions ('X', 'Y': not presented) at the start, in the middle and at
    # the end; the transitions into and out of them are not scored
    cut = max(2, len(order) - 2)
    rec = ['X'] + list(order[:cut]) + ['Y'] + list(order[cut:]) + ['X']
    egg = _egg(['red'] * n_items, rec)
    assert _score(egg) == 0.5


def test_two_item_list_has_no_score():
    # a -> b: b is the only candidate, no choice to score
    assert np.isnan(_score(_egg(['red', 'red'], 'ab')))
    assert np.isnan(_score(_egg([1, 5], 'ba', feature='size'), feature='size'))


def test_constant_numeric_feature_scores_exactly_half():
    egg = _egg([3.5] * 7, 'gabfc', feature='size')   # euclidean distances, all 0
    assert _score(egg, feature='size') == 0.5


@pytest.mark.parametrize('order', ['abcdefgh', 'hgfedcba', 'cafXbhd', 'dc'])
def test_constant_feature_scores_exactly_half_when_permuted(order):
    egg = _egg(['red'] * 8, order)
    np.random.seed(0)
    assert _score(egg, permute=True, n_perms=50) == 0.5


def test_constant_feature_on_example_data():
    egg = quail.load_example_data('automatic')
    fp = egg.analyze('fingerprint', features=['color', 'location']).data
    assert (fp['color'].dropna() == 0.5).all()
    assert (fp['location'].dropna() == 0.5).all()
    assert fp['color'].notna().sum() > 200


# ---- no ties ---------------------------------------------------------------

def test_nearest_scores_one_farthest_zero():
    sizes = [1, 2, 4, 8, 16, 32]
    # each recall is the nearest remaining item: 1 on every transition
    assert _score(_egg(sizes, 'abcdef', 'size'), 'size') == 1.0
    # a -> f -> b -> e -> c: each recall is the farthest remaining item
    # (the last transition, e -> c with candidates c d, is farthest too)
    assert _score(_egg(sizes, 'afbec', 'size'), 'size') == 0.0
    assert _weights(sizes, 'abcdef', 'size') == [1.0, 1.0]
    assert _weights(sizes, 'afbec', 'size') == [0.0, 0.0]


def test_no_ties_by_hand():
    # sizes 1 2 4 8 16: no two distances from an item are equal
    egg = _egg([1, 2, 4, 8, 16], 'cebad', feature='size')
    # c(4) -> e(16): candidates a b d e at 3 2 4 12 -> 0 farther, n=4 -> 0/3
    # e(16) -> b(2): candidates a b d at 15 14 8 -> 1 farther (a), n=3 -> 1/2
    # b(2) -> a(1): candidates a d at 1 6 -> 1 farther, n=2 -> 1/1
    # a(1) -> d(8): a single candidate -> NaN, left out
    # mean = (0 + 1/2 + 1) / 3 = 1/2
    assert _score(egg, feature='size') == pytest.approx(0.5, abs=1e-15)
    assert _weights([1, 2, 4, 8, 16], 'cebad', 'size') == pytest.approx([0.5, 0.5], abs=1e-15)


# ---- some candidates tied ---------------------------------------------------

def test_partial_ties_by_hand():
    # categories: a X, b X, c Y, d Y, e Y; recalls a c d b (e is not recalled)
    egg = _egg(['X', 'X', 'Y', 'Y', 'Y'], 'acdb', feature='category')
    # a -> c: candidates b c d e at distance 0 1 1 1; c is at 1
    #   n = 4, G = 0, E = 3 -> (0 + 2/2) / 3 = 1/3
    # c -> d: candidates b d e at distance 1 0 0; d is at 0
    #   n = 3, G = 1 (b), E = 2 -> (1 + 1/2) / 2 = 3/4
    # d -> b: candidates b e at distance 1 0; b is the farther
    #   n = 2, G = 0, E = 1 -> 0
    # mean = (1/3 + 3/4 + 0) / 3 = 13/36
    assert float(_transition_score(0, 3, 4)) == pytest.approx(1 / 3, abs=1e-15)
    assert float(_transition_score(1, 2, 3)) == 0.75
    assert float(_transition_score(0, 1, 2)) == 0.0
    assert _score(egg, feature='category') == pytest.approx(13 / 36, abs=1e-15)
    assert _weights(['X', 'X', 'Y', 'Y', 'Y'], 'acdb', 'category') == \
        pytest.approx([13 / 36] * 2, abs=1e-15)


def test_partial_ties_with_single_candidate_by_hand():
    egg = _egg(['X', 'Y', 'Y'], 'abc', feature='category')
    # a -> b: candidates b c at 1 1 -> all tied -> (0 + 1/2) / 1 = 0.5
    # b -> c: a single candidate -> NaN, left out; mean = 0.5
    assert _score(egg, feature='category') == 0.5
    egg = _egg(['X', 'X', 'Y', 'Y'], 'acbd', feature='category')
    # a -> c: candidates b c d at 0 1 1 -> G = 0, E = 2, n = 3 -> (1/2) / 2 = 1/4
    # c -> b: candidates b d at 1 0 -> G = 0, E = 1, n = 2 -> 0
    # b -> d: single candidate -> NaN; mean = (1/4 + 0) / 2 = 1/8
    assert _score(egg, feature='category') == 0.125


def test_temporal_ties_by_hand():
    # lags from c (position 2) in a list of 5: a 2, b 1, d 1, e 2
    egg = _egg(['r'] * 5, 'cdab')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        t = float(egg.analyze('temporal').data.values[0, 0])
    # c -> d: candidates a b d e at 2 1 1 2 -> G = 2, E = 2, n = 4 -> 2.5/3 = 5/6
    # d -> a: candidates a b e at 3 2 1 -> G = 0, E = 1, n = 3 -> 0
    # a -> b: candidates b e at 1 4 -> G = 1, E = 1, n = 2 -> 1
    # mean = (5/6 + 0 + 1) / 3 = 11/18
    assert t == pytest.approx(11 / 18, abs=1e-15)


def test_tied_score_lies_between_losing_and_winning_the_ties():
    for n in range(2, 25):
        for n_equal in range(1, n + 1):
            for n_greater in range(0, n - n_equal + 1):
                score = float(_transition_score(n_greater, n_equal, n))
                lose = n_greater / (n - 1)                     # behind all the tied
                win = (n_greater + n_equal - 1) / (n - 1)      # ahead of all the tied
                assert lose - 1e-15 <= score <= win + 1e-15
                assert score == pytest.approx((lose + win) / 2, abs=1e-15)


# ---- the permutation-corrected path uses the same scores ------------------

def test_all_sequences_at_once_equal_one_at_a_time_with_ties():
    rng = np.random.RandomState(3)
    matrices = [np.zeros((6, 6)),                                  # constant
                1.0 - np.eye(6),                                   # all different
                (np.arange(6)[:, None] % 2 != np.arange(6)[None, :] % 2) * 1.0,
                np.abs(np.subtract.outer(np.arange(6.0), np.arange(6.0)))]
    for distmat in matrices:
        orders = np.array(list(itertools.islice(itertools.permutations(range(6)), 0, 720, 7)))
        messy = rng.randint(-1, 6, size=(200, 8))                  # repeats, intrusions
        for block in (orders, messy):
            one_by_one = np.array([_clustering_score(distmat, list(o)) for o in block])
            np.testing.assert_array_equal(_clustering_scores(distmat, block), one_by_one)
    constant = _clustering_scores(matrices[0], messy)
    assert (constant[~np.isnan(constant)] == 0.5).all()


def test_permuted_score_by_hand():
    # three items with sizes 1 2 4, recalled a b c: a -> b scores 1 (closest
    # of b c), b -> c has a single candidate. Every order of three items has
    # one scored transition (the first); of the six orders, a b c (b at 1,
    # c at 3), b a c (a at 1, c at 2), c b a (b at 2, a at 3) choose the
    # closer candidate (1) and a c b, b c a, c a b the farther (0).
    # observed 1: below it 3/6, equal 3/6 -> 3/6 + (3/6) / 2 = 3/4
    egg = _egg([1, 2, 4], 'abc', feature='size')
    np.random.seed(0)
    score = _score(egg, feature='size', permute=True, n_perms=4000)
    assert score == pytest.approx(3 / 4, abs=0.03)
