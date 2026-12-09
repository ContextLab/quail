"""
Tests for a set of small fixes (release 0.3.0):

1. recalled items get the serial position ('temporal') of the presented item
   they are, not their output position
2. an item presented twice in a list: the k-th recall is the k-th presentation
4. OptimalPresenter: the 'random' strategy shuffles the presented items
5. simulate_list uses its arguments
6. stick-breaking: a feature with a small non-zero weight is not dropped
7. temporal clustering with match='best' is no longer 1.0 by construction
9. loadEL: the experimenter names are an argument
10. precision/distinctiveness: a clear error for text and scalar features
"""
import copy
import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

import quail
import quail.simulate as simulate
from quail.analysis.clustering import _match_exact
from quail.analysis.recmat import recall_matrix
from quail.fingerprint import (OptimalPresenter, Fingerprint, _sample,
                               _whole_units, _stick_indices,
                               compute_distances_dict)
from quail.helpers import match_presented, parse_egg
from tests.test_fix_io_load import psiturk  # noqa: F401  (a real psiTurk database)

# quail.load is the loading function; this is the module it lives in
load_module = importlib.import_module('quail.load')


@pytest.fixture(scope='module')
def automatic():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return quail.load_example_data('automatic')


@pytest.fixture(scope='module')
def naturalistic():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return quail.load_example_data('naturalistic')


def _values(egg, analysis, **kwargs):
    return egg.analyze(analysis, **kwargs).data.values.astype(float)


# 1. 'temporal' of recalled items ---------------------------------------------

def test_recalled_item_carries_serial_position_of_presented_item():
    egg = quail.Egg(pres=[[[{'item': 'a', 'size': 1}, {'item': 'b', 'size': 2}]]],
                    rec=[[[{'item': 'b', 'size': 2}]]])
    assert egg.pres.iloc[0, 1]['temporal'] == 1
    assert egg.rec.iloc[0, 0]['temporal'] == 1


def test_word_lists_recalls_get_serial_positions_and_intrusions_nan():
    egg = quail.Egg(pres=[[['cat', 'dog', 'bat'], ['pen', 'cup', 'hat']]],
                    rec=[[['bat', 'owl', 'cat'], ['hat']]])
    first = [(c['item'], c['temporal']) for c in egg.rec.loc[(0, 0)].values]
    assert first[0] == ('bat', 2)
    assert first[1][0] == 'owl' and np.isnan(first[1][1])     # not presented
    assert first[2] == ('cat', 0)
    assert egg.rec.loc[(0, 1)].values[0]['temporal'] == 2
    # padding is not an item and gets no position
    assert 'temporal' not in egg.rec.loc[(0, 1)].values[1]


def test_recalled_item_keeps_its_own_temporal_value():
    egg = quail.Egg(pres=[[[{'item': 'a'}, {'item': 'b'}]]],
                    rec=[[[{'item': 'b', 'temporal': 7}, {'item': 'a'}]]])
    assert egg.rec.iloc[0, 0]['temporal'] == 7
    assert egg.rec.iloc[0, 1]['temporal'] == 0


def test_first_list_without_recalls_does_not_break_the_others():
    egg = quail.Egg(pres=[[['a', 'b'], ['c', 'd']]], rec=[[[], ['d']]])
    cell = egg.rec.loc[(0, 1)].values[0]
    assert cell == {'item': 'd', 'temporal': 1}
    assert _values(egg, 'accuracy').ravel().tolist() == [0.0, 0.5]


def test_example_data_recalls_carry_serial_positions(automatic):
    n_checked = n_intrusions = 0
    for idx in automatic.pres.index:
        position = {c['item']: c['temporal'] for c in automatic.pres.loc[idx].values}
        for c in automatic.rec.loc[idx].values:
            if not isinstance(c.get('item'), str):
                continue
            if c['item'] in position:
                assert c['temporal'] == position[c['item']]
                n_checked += 1
            else:
                assert np.isnan(c['temporal'])
                n_intrusions += 1
    assert n_checked > 2000 and n_intrusions > 100


def test_survives_crack_and_save_load(automatic, tmp_path):
    part = automatic.crack(subjects=[0, 1], lists=[0, 1, 2])
    path = str(tmp_path / 'part.egg')
    part.save(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        loaded = quail.load(path)
    for a, b in zip(part.rec.values.ravel(), loaded.rec.values.ravel()):
        if isinstance(a.get('item'), str):
            assert a['item'] == b['item']
            np.testing.assert_equal(a['temporal'], b['temporal'])
    np.testing.assert_array_equal(_values(part, 'fingerprint'),
                                  _values(loaded, 'fingerprint'))


def test_exact_clustering_does_not_read_recalled_temporal(automatic):
    """Scores with match='exact' are the same whatever 'temporal' recalls carry"""
    part = automatic.crack(subjects=[0, 1])
    pres = [[[dict(c) for c in part.pres.loc[(s, l)].values] for l in range(8)]
            for s in range(2)]

    def recalls(temporal):
        out = []
        for s in range(2):
            lists = []
            for l in range(8):
                cells = [dict(c) for c in part.rec.loc[(s, l)].values
                         if isinstance(c.get('item'), str)]
                for i, c in enumerate(cells):
                    c['temporal'] = temporal(i, c)
                lists.append(cells)
            out.append(lists)
        return out

    output_position = quail.Egg(pres=copy.deepcopy(pres),
                                rec=recalls(lambda i, c: i))
    nonsense = quail.Egg(pres=copy.deepcopy(pres),
                         rec=recalls(lambda i, c: -3.5))
    for analysis in ['fingerprint', 'temporal']:
        expected = _values(part, analysis)
        assert np.isfinite(expected).any()
        np.testing.assert_array_equal(_values(output_position, analysis), expected)
        np.testing.assert_array_equal(_values(nonsense, analysis), expected)


def test_best_match_leaves_out_feature_a_recall_has_no_value_for():
    # 'owl' was not presented: it has no serial position, so it is matched
    # on its size alone (closest to 'dog')
    pres = [[[{'item': 'cat', 'size': 1.0}, {'item': 'dog', 'size': 5.0},
              {'item': 'bat', 'size': 9.0}]]]
    rec = [[[{'item': 'bat', 'size': 9.0}, {'item': 'owl', 'size': 5.5}]]]
    egg = quail.Egg(pres=pres, rec=rec)
    assert np.isnan(egg.rec.iloc[0, 1]['temporal'])
    recmat = recall_matrix(egg, match='best')
    assert recmat[0, :2].ravel().tolist() == [3.0, 2.0]
    assert _values(egg, 'accuracy', match='best')[0, 0] == pytest.approx(2 / 3)


@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'pfr', 'pnr', 'lagcrp'])
@pytest.mark.parametrize('match', ['best', 'smooth'])
def test_best_match_needs_a_feature_other_than_position(analysis, match):
    """
    An egg of bare items has no feature to compare recalled and presented
    items on: its only feature is the serial position quail adds, which a
    recalled item has only once it has been matched exactly.
    """
    egg = quail.Egg(pres=[[['cat', 'dog', 'bat', 'owl']]], rec=[[['bat', 'cat']]])
    assert egg.feature_names == ['temporal']
    with pytest.raises(ValueError, match='no features'):
        egg.analyze(analysis, match=match)
    assert np.isfinite(_values(egg, 'accuracy')).all()
    # asking for the position by name is still possible
    assert _values(egg, 'accuracy', match='best', features=['temporal'])[0, 0] == 0.5


# 2. an item presented twice ---------------------------------------------------

def test_match_presented_rule():
    assert match_presented(['a', 'b', 'a', 'c'], ['a', 'c', 'a']) == [0, 3, 2]
    # a third recall is a repeat of the first presentation; 'x' was not shown
    assert match_presented(['a', 'b', 'a', 'c'], ['a', 'a', 'x', 'a']) == [0, 2, -1, 0]
    assert match_presented(['a', 'b'], []) == []
    # items that cannot be hashed (lists, arrays)
    assert match_presented([[1, 2], [3, 4], [1, 2]], [[3, 4], [1, 2], [1, 2], [9]]) == [1, 0, 2, -1]
    assert match_presented([np.array([1, 2]), np.array([3, 4])], [np.array([3, 4])]) == [1]
    assert _match_exact(['a', 'b', 'a', 'c'], ['a', 'c', 'a']) == [0, 3, 2]


def test_repeated_presentation_is_credited_once_per_recall():
    pres = [[['a', 'b', 'a', 'c']]]
    once = quail.Egg(pres=copy.deepcopy(pres), rec=[[['a', 'c']]])
    twice = quail.Egg(pres=copy.deepcopy(pres), rec=[[['a', 'c', 'a']]])
    thrice = quail.Egg(pres=copy.deepcopy(pres), rec=[[['a', 'c', 'a', 'a']]])

    np.testing.assert_array_equal(recall_matrix(once), [[1, 4, np.nan, np.nan]])
    np.testing.assert_array_equal(recall_matrix(twice), [[1, 4, 3, np.nan]])
    np.testing.assert_array_equal(recall_matrix(thrice), [[1, 4, 3, 1]])

    assert _values(once, 'accuracy')[0, 0] == 0.5
    assert _values(twice, 'accuracy')[0, 0] == 0.75
    assert _values(thrice, 'accuracy')[0, 0] == 0.75
    assert _values(once, 'spc')[0].tolist() == [1, 0, 0, 1]
    assert _values(twice, 'spc')[0].tolist() == [1, 0, 1, 1]

    # the recalled items carry the position of the presentation they are
    assert [c['temporal'] for c in twice.rec.values[0]] == [0, 3, 2]

    # lag-CRP: the transitions are 1 -> 4 (lag +3) and 4 -> 3 (lag -1)
    crp = egg_lags(twice)
    assert crp[3] == 1.0 and crp[-1] == 1.0

    # temporal clustering: 1 -> 4 is the farthest of 3 candidates (0/2),
    # 4 -> 3 the closest of the 2 left (1/1); mean 0.5 (was (1/3 + 1) / 2)
    assert _values(twice, 'temporal')[0, 0] == pytest.approx((0 + 1) / 2)


def egg_lags(egg):
    data = egg.analyze('lagcrp').data
    return {lag: float(data[lag].iloc[0]) for lag in data.columns}


def test_lists_without_repeated_items_are_unchanged(automatic):
    """The rule only concerns items presented twice: same numbers as before"""
    part = automatic.crack(subjects=[0])
    for idx in part.pres.index:
        items = [c['item'] for c in part.pres.loc[idx].values]
        assert len(set(items)) == len(items)
        recalled = [c['item'] for c in part.rec.loc[idx].values
                    if isinstance(c.get('item'), str)]
        first = {item: i for i, item in enumerate(items)}
        assert match_presented(items, recalled) == [first.get(r, -1) for r in recalled]


# 4. OptimalPresenter, 'random' ------------------------------------------------

def _items(egg, which='pres'):
    return [c['item'] for c in getattr(egg, which).values[0]]


@pytest.mark.parametrize('how', ['strategy', 'method'])
def test_random_reorders_the_presented_items(automatic, how):
    one_list = automatic.crack(subjects=[0], lists=[0])
    original = _items(one_list)
    features = {c['item']: c for c in one_list.pres.values[0]}
    orders = set()
    for seed in range(5):
        np.random.seed(seed)
        if how == 'strategy':
            new = OptimalPresenter(strategy='random').order(one_list)
        else:
            fp = Fingerprint(init=automatic.crack(subjects=[0]))
            new = OptimalPresenter(strategy='stabilize', fingerprint=fp).order(
                one_list, method='random')
        order = _items(new)
        assert sorted(order) == sorted(original)
        # like the other strategies: the recalls are the items in the new
        # order (not a shuffle of the subject's recalls and their padding)
        assert _items(new, 'rec') == order
        for cell in new.pres.values[0]:
            for feature in ['category', 'size', 'firstLetter', 'wordLength', 'color']:
                assert cell[feature] == features[cell['item']][feature]
        orders.add(tuple(order))
    assert tuple(original) not in orders and len(orders) == 5


# 5. simulate_list -------------------------------------------------------------

def test_simulate_list_uses_nwords_and_ncats():
    np.random.seed(0)
    default = simulate.simulate_list()
    assert len(default) == 16 and default['CATEGORY'].nunique() == 4
    assert default['GROUP'].nunique() == 1
    for nwords, ncats in [(8, 2), (4, 4), (4, 1), (12, 3), (6, 2)]:
        words = simulate.simulate_list(nwords=nwords, ncats=ncats)
        assert len(words) == nwords
        assert words['WORD'].nunique() == nwords
        assert words['CATEGORY'].nunique() == ncats
        assert set(words['CATEGORY'].value_counts()) == {nwords // ncats}
        assert words['GROUP'].nunique() == 1
        assert all(len(c) == 3 and all(0 <= v < 255 for v in c) for c in words['COLOR'])


def test_simulate_list_is_reproducible_and_random():
    np.random.seed(3)
    a = simulate.simulate_list(nwords=8, ncats=2)
    np.random.seed(3)
    b = simulate.simulate_list(nwords=8, ncats=2)
    c = simulate.simulate_list(nwords=8, ncats=2)
    assert a['WORD'].tolist() == b['WORD'].tolist()
    assert a['WORD'].tolist() != c['WORD'].tolist()


@pytest.mark.parametrize('kwargs, word', [
    (dict(nrec=10), 'nrec'), (dict(nwords=10, ncats=4), 'nwords'),
    (dict(nwords=20, ncats=4), 'nwords'), (dict(ncats=5, nwords=20), 'ncats'),
    (dict(ncats=0), 'ncats'), (dict(nwords=2.5), 'nwords')])
def test_simulate_list_rejects_what_it_cannot_do(kwargs, word):
    with pytest.raises(ValueError, match=word):
        simulate.simulate_list(**kwargs)


# 6. stick-breaking weights below one unit ---------------------------------------

def test_small_feature_weight_is_not_dropped():
    stick = np.power([0.9, 0.3], 4) * 100           # 65.61 and 0.81
    assert stick[1] < 1
    np.testing.assert_array_equal(_whole_units(stick), [stick[0], 1.0])
    rng = np.random.RandomState(0)
    draws = np.bincount([_sample(rng, _whole_units(stick)) for _ in range(20000)],
                        minlength=2)
    # one unit of the 66 (65 + 1) whole units of the stick
    assert draws[1] > 0
    assert draws[1] / draws.sum() == pytest.approx(1 / 66, abs=0.004)
    # zero, negative and missing weights are still never drawn
    np.testing.assert_array_equal(_whole_units([0.0, -0.2, 3.7, np.nan, 0.5]),
                                  [0.0, -0.2, 3.7, np.nan, 1.0])
    assert set(_sample(rng, _whole_units([0.0, 40.0, 0.2])) for _ in range(3000)) == {1, 2}


def test_stick_order_uses_a_feature_with_a_small_weight():
    """
    Two items per category, sizes all different.  With a fingerprint of
    (category 0.3, size 0) every draw must use 'category' (the only feature
    with a weight): the list comes out grouped by category far more often
    than chance.  Before the fix the weight 0.3 ** 4 * 100 = 0.81 counted as
    0, so no feature had a weight and features were drawn uniformly.
    """
    pres = [{'item': 'w%d' % i, 'category': 'AB'[i % 2] * 1, 'size': float(i)}
            for i in range(8)]
    egg = quail.Egg(pres=[[copy.deepcopy(pres)]], rec=[[copy.deepcopy(pres)]],
                    dist_funcs={'category': 'match', 'size': 'euclidean'})
    items, rec, feature_dicts, dist_funcs = parse_egg(egg)
    dist_dict = compute_distances_dict(egg)
    category = {c['item']: c['category'] for c in pres}

    def same_category_transitions(fingerprint, seed):
        rng = np.random.RandomState(seed)
        order = _stick_indices(items, dist_dict, 'stabilize', fingerprint,
                               ['category', 'size'], 4, 3, rng)
        cats = [category[items[i]] for i in order]
        return np.mean([a == b for a, b in zip(cats[:-1], cats[1:])])

    low = np.mean([same_category_transitions([0.3, 0.0], s) for s in range(300)])
    high = np.mean([same_category_transitions([0.9, 0.0], s) for s in range(300)])
    # a low score is still a weight: the same feature is drawn every time
    assert low == pytest.approx(high, abs=0.03)
    assert low > 0.7


# 7. temporal clustering with match='best' ---------------------------------------

def test_temporal_best_match_is_not_one_by_construction():
    pres = [[[str(i) for i in range(8)]]]
    scrambled = quail.Egg(pres=copy.deepcopy(pres),
                          rec=[[['5', '0', '7', '2', '6', '1']]])
    exact = _values(scrambled, 'temporal')[0, 0]
    best = _values(scrambled, 'temporal', match='best')[0, 0]
    assert exact < 0.6
    assert best == exact
    forward = quail.Egg(pres=copy.deepcopy(pres), rec=[[['0', '1', '2', '3']]])
    assert _values(forward, 'temporal', match='best')[0, 0] == 1.0


def test_temporal_best_match_on_example_data(automatic):
    part = automatic.crack(subjects=[0, 1])
    best = _values(part, 'temporal', match='best').ravel()
    exact = _values(part, 'temporal').ravel()
    assert np.isfinite(best).all()
    assert (best < 1).any() and best.mean() < 0.9
    # lists whose recalls are all list items, each recalled once: the same
    clean = []
    for row, idx in enumerate(part.pres.index):
        items = [c['item'] for c in part.pres.loc[idx].values]
        recalled = [c['item'] for c in part.rec.loc[idx].values
                    if isinstance(c.get('item'), str)]
        if len(set(recalled)) == len(recalled) and set(recalled) <= set(items):
            clean.append(row)
    assert len(clean) >= 3
    np.testing.assert_allclose(best[clean], exact[clean], rtol=0, atol=1e-12)


# 9. loadEL experimenters ----------------------------------------------------------

def test_loadEL_experimenters_argument(psiturk):  # noqa: F811
    args = dict(dbpath=psiturk['db'], recpath=psiturk['recpath'],
                wordpool=psiturk['wordpool'], experiments=['1.0', '2.0'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        default = quail.loadEL(**args)
        named = quail.loadEL(experimenters=load_module.EL_EXPERIMENTERS, **args)
        stranger = quail.loadEL(experimenters=['A Stranger'], **args)
        one = quail.loadEL(experimenters='kirsten', **args)
    assert default.meta == {'ids': ['debugA1:debugB1', 'debugA2:debugB2']}
    assert named.meta == default.meta
    assert stranger.meta == {'ids': ['debugA3:debugB3']}
    assert one.meta == {'ids': ['debugA1:debugB1']}
    assert 'kirsten' in load_module.EL_EXPERIMENTERS and len(load_module.EL_EXPERIMENTERS) == 21


# 10. precision / distinctiveness on text and scalar features -----------------------

@pytest.mark.parametrize('analysis', ['precision', 'distinctiveness'])
def test_precision_rejects_text_and_scalar_features(automatic, naturalistic, analysis):
    part = automatic.crack(subjects=[0], lists=[0, 1])
    with pytest.raises(ValueError, match="'category'.*text"):
        part.analyze(analysis, features=['category'])
    with pytest.raises(ValueError, match="'wordLength'.*single numbers"):
        part.analyze(analysis, features=['wordLength'])
    with pytest.raises(ValueError, match="'temporal'.*single numbers"):
        naturalistic.analyze(analysis, features=['topics', 'temporal'])
    # a single feature name, and the vector features, still work
    data = naturalistic.analyze(analysis, features='topics').data
    assert list(data.columns) == ['topics']
    assert np.isfinite(data.values.astype(float)).all()
    np.testing.assert_array_equal(data.values, naturalistic.analyze(analysis).data.values)
    vectors = part.analyze(analysis, features=['color', 'location']).data
    assert vectors.shape == (2, 2)


def test_precision_of_scalar_feature_with_another_distance(automatic):
    part = automatic.crack(subjects=[0], lists=[0, 1])
    values = _values(part, 'precision', features=['wordLength'], distance='euclidean')
    assert np.isfinite(values).all()
    # recalled list items have the word length of a presented item
    assert (values <= 1).all()


# best matching: a recalled item without the feature ---------------------------

def test_best_match_of_a_recalled_item_without_the_feature():
    """
    A recalled item given without the feature that items are compared on
    (here a word that was not presented) is not a recall of any presented
    item; the recalls around it are matched as usual.  This used to raise
    KeyError.
    """
    egg = quail.Egg(pres=[[[{'item': 'a', 'size': 1.}, {'item': 'b', 'size': 5.},
                            {'item': 'c', 'size': 9.}]]],
                    rec=[[[{'item': 'c', 'size': 9.}, {'item': 'zzz'},
                           {'item': 'a', 'size': 1.}]]])
    for features in (['size'], ['size', 'temporal']):
        recmat = recall_matrix(egg, match='best', features=features)
        np.testing.assert_array_equal(np.ravel(recmat), [3, np.nan, 1])
    assert _values(egg, 'accuracy', match='best', features=['size'])[0, 0] == 2 / 3
    np.testing.assert_array_equal(
        _values(egg, 'spc', match='best', features=['size'])[0], [1, 0, 1])


def test_best_match_on_example_data_with_recalls_without_features(automatic):
    # the transcribed recalls of words that were not presented have no features
    part = automatic.crack(subjects=[0, 1])
    assert any('wordLength' not in c and isinstance(c.get('item'), str)
               for c in part.rec.values.ravel())
    best = _values(part, 'accuracy', match='best', features=['wordLength', 'firstLetter', 'category'])
    exact = _values(part, 'accuracy')
    assert np.isfinite(best).all() and best.shape == exact.shape
    assert (best > 0).any() and (best <= 1).all()
