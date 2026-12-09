"""Tests for the Fingerprint and OptimalPresenter classes on real example data."""
import inspect

import numpy as np
import pytest

import quail
from quail.fingerprint import Fingerprint, OptimalPresenter

FEATURES = ['color', 'location', 'category', 'firstLetter', 'size',
            'wordLength', 'temporal']


@pytest.fixture(scope='module')
def egg():
    return quail.load_example_data('automatic')


@pytest.fixture(scope='module')
def subject(egg):
    return egg.crack(subjects=[0])


@pytest.fixture(scope='module')
def one_list(egg):
    return egg.crack(subjects=[0], lists=[0])


def _items(e):
    return list(e.get_pres_items().values[0])


def _list_fingerprint(e):
    """Fingerprint of a one-list egg, computed through the public analysis."""
    return e.analyze('fingerprint').data.values[0]


# item 1 ---------------------------------------------------------------------

def test_init_sets_named_features(egg, subject):
    assert egg.feature_names == FEATURES
    fp = Fingerprint(init=subject)
    assert fp.features == FEATURES
    assert fp.n == 1
    expected = np.nanmean(subject.analyze('fingerprint').data.values, 0)
    np.testing.assert_allclose(np.asarray(fp.state, dtype=float), expected)


def test_init_with_feature_subset(subject):
    fp = Fingerprint(init=subject, features=['category', 'size'])
    assert fp.features == ['category', 'size']
    full = Fingerprint(init=subject, features='all')
    assert full.features == FEATURES
    idx = [FEATURES.index('category'), FEATURES.index('size')]
    np.testing.assert_allclose(np.asarray(fp.state, dtype=float),
                               np.asarray(full.state, dtype=float)[idx])


def test_stick_with_initialized_fingerprint(subject, one_list):
    np.random.seed(0)
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(strategy='stabilize', fingerprint=fp)
    reordered = presenter.order(one_list, method='stick')
    assert sorted(_items(reordered)) == sorted(_items(one_list))
    assert len(_items(reordered)) == 16


# item 2 ---------------------------------------------------------------------

@pytest.mark.parametrize('strategy', ['stabilize', 'destabilize', 'random'])
@pytest.mark.parametrize('method', ['permute', 'stick', 'best_stick',
                                    'best_choice', 'random'])
def test_every_method_and_strategy_reorders(subject, one_list, method, strategy):
    np.random.seed(1)
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(strategy=strategy, fingerprint=fp)
    reordered = presenter.order(one_list, method=method, nperms=4)
    assert isinstance(reordered, quail.Egg)
    assert reordered.n_subjects == 1 and reordered.n_lists == 1
    assert sorted(_items(reordered)) == sorted(_items(one_list))
    # the features travel with their items
    original = {d['item']: d for d in one_list.pres.values[0]}
    for d in reordered.pres.values[0]:
        for feature in ['category', 'size', 'firstLetter', 'wordLength']:
            assert d[feature] == original[d['item']][feature]


def test_strategy_argument_overrides_presenter_strategy(subject, one_list):
    np.random.seed(2)
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(strategy='random', fingerprint=fp)
    reordered = presenter.order(one_list, method='best_stick', nperms=3,
                                strategy='destabilize')
    assert sorted(_items(reordered)) == sorted(_items(one_list))


def test_unknown_method_and_strategy_raise(subject, one_list):
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(strategy='stabilize', fingerprint=fp)
    with pytest.raises(ValueError, match='best_stick'):
        presenter.order(one_list, method='nonsense')
    with pytest.raises(ValueError, match='destabilize'):
        presenter.order(one_list, method='stick', strategy='nonsense')


def test_no_fingerprint_gives_clear_error(one_list):
    presenter = OptimalPresenter(strategy='stabilize')
    with pytest.raises(ValueError, match='fingerprint'):
        presenter.order(one_list, method='permute', nperms=3)


def test_stabilize_is_closer_to_target_than_destabilize(subject, one_list):
    """With the same candidate orders, 'stabilize' picks the candidate whose
    fingerprint is nearest the target and 'destabilize' the farthest."""
    from scipy.spatial.distance import cdist
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(fingerprint=fp)
    target = np.array(fp.state, dtype=float, ndmin=2)

    def dist(e):
        ordered = quail.Egg(pres=[[list(e.pres.values[0])]],
                            rec=[[list(e.pres.values[0])]])
        w = np.array(_list_fingerprint(ordered), dtype=float, ndmin=2)
        return cdist(target, w, 'euclidean')[0, 0]

    np.random.seed(3)
    near = presenter.order(one_list, method='permute', nperms=40,
                           strategy='stabilize', distfun='euclidean')
    np.random.seed(3)
    far = presenter.order(one_list, method='permute', nperms=40,
                          strategy='destabilize', distfun='euclidean')
    assert dist(near) < dist(far)


# item 3 ---------------------------------------------------------------------

def test_update_is_running_mean_from_init(egg):
    lists = [egg.crack(subjects=[0], lists=[i]) for i in range(4)]
    per_list = np.array([_list_fingerprint(l) for l in lists], dtype=float)
    assert not np.isnan(per_list).any()

    fp = Fingerprint(init=lists[0])
    np.testing.assert_allclose(np.asarray(fp.state, dtype=float), per_list[0])
    for k in range(1, 4):
        fp.update(lists[k])
        assert fp.n == k + 1
        np.testing.assert_allclose(np.asarray(fp.state, dtype=float),
                                   per_list[:k + 1].mean(0), rtol=1e-12)
    assert len(fp.history) == 4
    np.testing.assert_allclose(np.array(fp.history, dtype=float), per_list)


def test_update_is_running_mean_from_empty(egg):
    lists = [egg.crack(subjects=[1], lists=[i]) for i in range(3)]
    per_list = np.array([_list_fingerprint(l) for l in lists], dtype=float)
    fp = Fingerprint()
    for k in range(3):
        fp.update(lists[k])
        assert fp.n == k + 1
        np.testing.assert_allclose(np.asarray(fp.state, dtype=float),
                                   per_list[:k + 1].mean(0), rtol=1e-12)
    assert fp.features == FEATURES


def test_update_weights_prior_state_by_n(egg):
    one = egg.crack(subjects=[2], lists=[0])
    new = np.array(_list_fingerprint(one), dtype=float)
    prior = np.full(7, 0.5)
    fp = Fingerprint(state=prior.copy(), n=3)
    fp.update(one)
    assert fp.n == 4
    np.testing.assert_allclose(fp.state, (prior * 3 + new) / 4, rtol=1e-12)


# item 4 ---------------------------------------------------------------------

@pytest.mark.parametrize('method', ['permute', 'best_stick', 'best_choice'])
def test_serial_and_parallel_give_identical_orders(subject, one_list, method):
    fp = Fingerprint(init=subject)
    presenter = OptimalPresenter(strategy='stabilize', fingerprint=fp)
    np.random.seed(11)
    serial = presenter.order(one_list, method=method, nperms=4, parallel=False)
    np.random.seed(11)
    par = presenter.order(one_list, method=method, nperms=4, parallel=True)
    np.random.seed(11)
    serial_again = presenter.order(one_list, method=method, nperms=4,
                                   parallel=False)
    assert _items(serial) == _items(par)
    assert _items(serial) == _items(serial_again)
    assert _items(serial) != _items(one_list)


def test_order_is_serial_by_default_for_small_inputs():
    sig = inspect.signature(OptimalPresenter.order)
    assert sig.parameters['parallel'].default is None
    from quail.fingerprint import _use_parallel
    assert _use_parallel(None, 10) is False
    assert _use_parallel(None, 2500) is True
    assert _use_parallel(False, 2500) is False
    assert _use_parallel(True, 2) is True


# item 5 ---------------------------------------------------------------------

def _documented_params(doc):
    names = []
    lines = doc.split('\n')
    for line in lines:
        stripped = line.strip()
        if ' : ' in stripped and not stripped.startswith(('(', '-')):
            names.append(stripped.split(' : ')[0])
    return names


@pytest.mark.parametrize('cls', [Fingerprint, OptimalPresenter])
def test_class_docstring_matches_signature(cls):
    params = [p for p in inspect.signature(cls.__init__).parameters
              if p != 'self']
    doc = inspect.getdoc(cls)
    section = doc.split('Parameters\n----------')[1].split('Attributes\n----------')[0]
    assert _documented_params(section) == params


def test_fingerprint_docstring_states_real_defaults():
    doc = inspect.getdoc(Fingerprint)
    assert 'dist_funcs' not in doc and 'meta :' not in doc
    assert 'default: False' in doc
    assert inspect.signature(Fingerprint.__init__).parameters['permute'].default is False


def test_presenter_docstring_is_its_own():
    doc = inspect.getdoc(OptimalPresenter)
    assert 'init : quail.Egg' not in doc
    for word in ['stabilize', 'destabilize', 'random', 'alpha', 'tau']:
        assert word in doc
