"""Distance functions: one resolver, used by every analysis (issue #108)"""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

import quail
from quail import Egg
from quail.distance import get_distance, feature_distances, dist_funcs


def sized_egg(dist=None, rec=None):
    # one subject, one list; sizes 1, 2, 4, 8 and a text feature
    pres = [[[{'item': w, 'size': s, 'kind': k} for w, s, k in
              zip(['a', 'b', 'c', 'd'], [1, 2, 4, 8], ['x', 'x', 'y', 'y'])]]]
    rec = rec or [[[{'item': w, 'size': s, 'kind': k} for w, s, k in
                    zip(['a', 'b', 'c', 'd'], [1, 2, 4, 8], ['x', 'x', 'y', 'y'])]]]
    return Egg(pres=pres, rec=rec, dist_funcs=dist)


def neg_abs(a, b):
    return -abs(a - b)


def test_get_distance_names_and_callables():
    assert get_distance('match') is dist_funcs['match']
    assert get_distance('euclidean') is dist_funcs['euclidean']
    assert get_distance(b'correlation') is dist_funcs['correlation']
    assert get_distance(neg_abs) is neg_abs
    # any scipy metric name: |3| + |4| = 7
    city = get_distance('cityblock')
    assert city([0, 0], [3, 4]) == 7.0
    assert city.cdist_metric == 'cityblock'
    a = np.random.RandomState(0).rand(5, 4)
    cos = get_distance('cosine')
    assert cos(a[0], a[1]) == pytest.approx(cdist(a[:1], a[1:2], 'cosine')[0, 0])


@pytest.mark.parametrize('bad', ['nonsense', '', 3, None, ['euclidean']])
def test_get_distance_unknown(bad):
    with pytest.raises(ValueError) as err:
        get_distance(bad)
    for name in ('correlation', 'euclidean', 'match'):
        assert repr(name) in str(err.value)
    assert 'callable' in str(err.value)


def test_feature_distances():
    own = {'size': 'euclidean', 'kind': 'match'}
    assert feature_distances(own, None) == own
    assert feature_distances(own, None) is not own
    assert feature_distances(own, {'size': 'cosine'}) == {'size': 'cosine', 'kind': 'match'}
    one = feature_distances(own, 'cityblock')
    assert one['size'] == one['kind'] == one['anything else'] == 'cityblock'
    assert one.get('item') == 'cityblock'
    with pytest.raises(ValueError):
        feature_distances(own, {'size': 'nonsense'})
    assert own == {'size': 'euclidean', 'kind': 'match'}


def test_lambda_strings_are_rejected_and_not_run(tmp_path):
    # a string is a name, never code: evaluating either of these would
    # create a file
    target = tmp_path / 'made_by_eval.txt'
    specs = ["lambda a, b: open(%r, 'w')" % str(target),
             "lambda a, b: np.savetxt(%r, [1])" % str(target),
             "__import__('pathlib').Path(%r).touch()" % str(target),
             'lambda a, b: abs(a - b)']
    for spec in specs:
        with pytest.raises(ValueError, match='never evaluated'):
            get_distance(spec)
        # through analyze(..., distance=...)
        for kwargs in (dict(analysis='fingerprint'),
                       dict(analysis='spc', match='best', features=['size']),
                       dict(analysis='fingerprint', distance=None)):
            kwargs.setdefault('distance', spec)
            if kwargs['distance'] is None:
                continue
            with pytest.raises(ValueError, match='callable'):
                quail.analyze(sized_egg(), **kwargs)
        with pytest.raises(ValueError, match='callable'):
            quail.analyze(sized_egg(), analysis='fingerprint', distance={'size': spec})
        # through Egg(dist_funcs=...) followed by an analysis
        egg = sized_egg(dist={'size': spec})
        assert egg.dist_funcs['size'] == spec
        with pytest.raises(ValueError, match='callable'):
            egg.analyze('fingerprint')
        with pytest.raises(ValueError, match='callable'):
            egg.analyze('accuracy', match='best', features=['size'])
        assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_clustering_uses_egg_dist_funcs_by_default():
    # recalled in presentation order a, b, c, d (sizes 1, 2, 4, 8).
    # score = (farther + (tied - 1) / 2) / (candidates - 1); one candidate: NaN
    # size, euclidean: every recall is the closest remaining item -> 1.0
    # kind, match: a->b same kind among {b,c,d}: (2 + 0) / 2 = 1; b->c:
    # c and d both differ, tied: (0 + 1/2) / 1 = .5; c->d: one candidate,
    # NaN -> mean .75 (was 11/12)
    fegg = sized_egg().analyze('fingerprint', features=['size', 'kind'])
    assert fegg.data.values[0] == pytest.approx([1.0, 0.75])


def test_clustering_distance_overrides():
    egg = sized_egg()
    # a callable for one feature: with the sign of the distance flipped, the
    # recalled item is always the farthest of the remaining ones:
    # a->b: 0/2, b->c: 0/1, c->d: one candidate, NaN -> mean 0 (was 11/18);
    # kind is unchanged (.75, was 11/12)
    fegg = egg.analyze('fingerprint', features=['size', 'kind'],
                       distance={'size': neg_abs})
    assert fegg.data.values[0] == pytest.approx([0.0, 0.75])
    # a scipy name for one feature (cityblock = euclidean for one number)
    fegg = egg.analyze('fingerprint', features=['size', 'kind'],
                       distance={'size': 'cityblock'})
    assert fegg.data.values[0] == pytest.approx([1.0, 0.75])
    # one distance for all features: 'match' on size makes all sizes differ,
    # so every transition is a tie: (0 + 2/2)/2 = .5, (0 + 1/2)/1 = .5, and
    # c->d has one candidate (NaN) -> .5 (was (2/3 + 3/4 + 1)/3); kind .75
    fegg = egg.analyze('fingerprint', features=['size', 'kind'], distance='match')
    assert fegg.data.values[0] == pytest.approx([0.5, 0.75])
    # the egg's own entry is what distance=None uses
    egg.dist_funcs['size'] = neg_abs
    assert egg.analyze('fingerprint', features=['size']).data.values[0] == pytest.approx([0.0])
    # and the egg is not changed by an override
    egg.analyze('fingerprint', features=['size'], distance='cityblock')
    assert egg.dist_funcs['size'] is neg_abs and egg.dist_funcs['kind'] == 'match'


def test_clustering_parallel_with_callable():
    egg = quail.load_example_data('automatic').crack(subjects=[0])
    kw = dict(analysis='fingerprint', features=['wordLength'],
              listgroup=['all'] * 8, distance={'wordLength': neg_abs})
    serial = quail.analyze(egg, **kw).data
    par = quail.analyze(egg, parallel=True, n_jobs=2, **kw).data
    np.testing.assert_array_equal(serial.values, par.values)
    assert not np.allclose(serial.values,
                           quail.analyze(egg, **dict(kw, distance=None)).data.values)


def test_best_match_uses_egg_dist_funcs():
    rec = [[[{'item': 'r1', 'size': 7.5, 'kind': 'y'}, {'item': 'r2', 'size': 1.2, 'kind': 'x'}]]]
    egg = sized_egg(rec=rec)
    # size, euclidean (the egg's default, and the old default of distance):
    # 7.5 is closest to 8 (position 4), 1.2 to 1 (position 1)
    for distance in (None, 'euclidean'):
        fegg = egg.analyze('spc', match='best', features=['size'], distance=distance)
        assert fegg.data.values[0].tolist() == [1.0, 0.0, 0.0, 1.0]
    # kind, match: 'y' first matches position 3, 'x' position 1.  (Before,
    # the default distance was 'euclidean' whatever the egg said, which
    # cannot compare text.)
    fegg = egg.analyze('spc', match='best', features=['kind'])
    assert fegg.data.values[0].tolist() == [1.0, 0.0, 1.0, 0.0]
    # a callable: distance | |a-b| - 3 |.  7.5 -> 3.5, 2.5, .5, 2.5: position
    # 3; 1.2 -> 2.8, 2.2, .2, 3.8: position 3
    near3 = lambda a, b: abs(abs(a - b) - 3)
    fegg = egg.analyze('spc', match='best', features=['size'], distance=near3)
    assert fegg.data.values[0].tolist() == [0.0, 0.0, 1.0, 0.0]
    fegg = egg.analyze('accuracy', match='best', features=['size'],
                       distance={'size': near3})
    assert fegg.data.values[0].tolist() == [0.25]
    # the egg's dist_funcs entry is used when distance is not given
    egg.dist_funcs['size'] = near3
    fegg = egg.analyze('spc', match='best', features=['size'])
    assert fegg.data.values[0].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_naturalistic_defaults_unchanged():
    # the egg's distance for 'topics' is 'correlation' (the distance of the
    # paper the data come from), and it is the default
    egg = quail.load_example_data('naturalistic').crack(subjects=[0, 1, 2])
    assert egg.dist_funcs['topics'] == 'correlation'
    for match in ('best', 'smooth'):
        default = egg.analyze('spc', match=match, features=['topics']).data
        explicit = egg.analyze('spc', match=match, features=['topics'],
                               distance='correlation').data
        np.testing.assert_array_equal(default.values, explicit.values)
    corr = egg.analyze('spc', match='smooth', features=['topics'],
                       distance='euclidean').data
    by_dict = egg.analyze('spc', match='smooth', features=['topics'],
                          distance={'topics': 'euclidean'}).data
    np.testing.assert_array_equal(corr.values, by_dict.values)
    assert not np.allclose(corr.values, default.values)
    cosine = egg.analyze('spc', match='smooth', features=['topics'], distance='cosine').data
    assert np.isfinite(cosine.values).all()
    assert not np.allclose(cosine.values, corr.values)


def test_reset_dist_funcs():
    egg = sized_egg(dist={'size': neg_abs, 'kind': 'euclidean'})
    assert egg.dist_funcs['size'] is neg_abs
    out = egg.reset_dist_funcs()
    assert out is egg.dist_funcs
    assert out == {'size': 'euclidean', 'kind': 'match', 'temporal': 'euclidean'}
    auto = quail.load_example_data('automatic')
    before = dict(auto.dist_funcs)
    auto.dist_funcs['color'] = 'cosine'
    assert auto.reset_dist_funcs() == before


def test_save_and_load_dist_funcs(tmp_path):
    egg = sized_egg(dist={'size': 'cityblock'})
    egg.save(str(tmp_path / 'named'))
    loaded = quail.load_egg(str(tmp_path / 'named.egg'))
    assert loaded.dist_funcs == egg.dist_funcs
    assert loaded.dist_funcs['size'] == 'cityblock'
    np.testing.assert_array_equal(loaded.analyze('fingerprint').data.values,
                                  egg.analyze('fingerprint').data.values)
    # functions are not written to files: clear error naming the feature
    for func in (neg_abs, lambda a, b: abs(a - b)):
        egg = sized_egg(dist={'size': func})
        with pytest.raises(ValueError, match="feature 'size'"):
            egg.save(str(tmp_path / 'callable'))
        assert not (tmp_path / 'callable.egg').exists()
        egg.reset_dist_funcs()
        egg.save(str(tmp_path / 'callable'))
        assert quail.load_egg(str(tmp_path / 'callable.egg')).dist_funcs['size'] == 'euclidean'
        (tmp_path / 'callable.egg').unlink()
