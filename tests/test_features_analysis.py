"""posgroup (#52), counterbalancing (#34), custom analyses (#31), lists of
eggs and analyses (#51), FriedEgg.summary (#97), precision and
distinctiveness (#116)"""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import zscore

import quail
from quail import Egg
from quail.helpers import expand_listgroup, format2tidy

PRES = [[['cat', 'dog', 'bat', 'hat'], ['a', 'b', 'c', 'd']],
        [['cat', 'dog', 'bat', 'hat'], ['a', 'b', 'c', 'd']]]
REC = [[['bat', 'cat'], ['d', 'a', 'b', 'zzz']],
       [['dog'], ['c', 'd']]]
# accuracy:  subject 0: 2/4, 3/4 ('zzz' was not presented); subject 1: 1/4, 2/4
POS = ['start', 'start', 'end', 'end']
# by position group (start = positions 1-2, end = positions 3-4):
#   subject 0, list 0: start cat -> 1/2;   end bat -> 1/2
#   subject 0, list 1: start a, b -> 2/2;  end d -> 1/2
#   subject 1, list 0: start dog -> 1/2;   end -> 0/2
#   subject 1, list 1: start -> 0/2;       end c, d -> 2/2


def make_egg(**kwargs):
    return Egg(pres=deepcopy(PRES), rec=deepcopy(REC), **kwargs)


# ---------------------------------------------------------------- posgroup

def test_posgroup_accuracy():
    fegg = quail.analyze(make_egg(), analysis='accuracy', posgroup=POS)
    assert fegg.analysis == 'accuracy'
    assert list(fegg.data.columns) == ['start', 'end']
    assert fegg.data.values.tolist() == [[.5, .5], [1., .5], [.5, 0.], [0., 1.]]
    assert fegg.data.index.tolist() == [(0, 0), (0, 1), (1, 0), (1, 1)]
    # labels in order of first appearance; groups need not be contiguous
    fegg = make_egg().analyze('accuracy', posgroup=[2, 1, 1, 2])
    assert list(fegg.data.columns) == [2, 1]
    # list (0, 0): group 2 = cat, hat -> 1/2; group 1 = dog, bat -> 1/2
    # list (0, 1): group 2 = a, d -> 2/2; group 1 = b, c -> 1/2
    assert fegg.data.values[:2].tolist() == [[.5, .5], [1., .5]]


def test_posgroup_composes_with_grouping():
    fegg = make_egg().analyze('accuracy', posgroup=POS, listgroup=['x', 'x'])
    assert fegg.data.values.tolist() == [[.75, .5], [.25, .5]]
    fegg = make_egg().analyze('accuracy', posgroup=POS, listgroup=['x', 'x'],
                              subjgroup=['g', 'g'])
    assert fegg.data.values.tolist() == [[.5, .5]]
    assert fegg.data.index.tolist() == [('g', 'x')]
    # the groups of one list sum to the plain accuracy, weighted by size
    plain = make_egg().analyze('accuracy').data.values[:, 0]
    split = make_egg().analyze('accuracy', posgroup=POS).data.values
    assert np.allclose(split.mean(axis=1), plain)


def test_posgroup_real_data_matches_spc():
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1, 2])
    posgroup = ['start'] * 3 + ['middle'] * 10 + ['end'] * 3
    acc = egg.analyze('accuracy', posgroup=posgroup).data
    spc = egg.analyze('spc').data
    assert list(acc.columns) == ['start', 'middle', 'end']
    np.testing.assert_allclose(acc['start'].values, spc.iloc[:, :3].mean(axis=1).values)
    np.testing.assert_allclose(acc['middle'].values, spc.iloc[:, 3:13].mean(axis=1).values)
    np.testing.assert_allclose(acc['end'].values, spc.iloc[:, 13:].mean(axis=1).values)


def test_posgroup_short_lists_and_best_match():
    # second list has 2 items: positions 3-4 do not exist there -> NaN
    egg = Egg(pres=[[['a', 'b', 'c', 'd'], ['e', 'f']]], rec=[[['d'], ['f', 'e']]])
    data = egg.analyze('accuracy', posgroup=POS).data.values
    assert data[0].tolist() == [0., .5]
    assert data[1][0] == 1. and np.isnan(data[1][1])
    # best match on a feature: 7.5 -> size 8 (position 4), 1.2 -> size 1
    pres = [[[{'item': w, 'size': s} for w, s in zip('abcd', [1, 2, 4, 8])]]]
    rec = [[[{'item': 'r1', 'size': 7.5}, {'item': 'r2', 'size': 1.2}]]]
    egg = Egg(pres=pres, rec=rec)
    data = egg.analyze('accuracy', posgroup=POS, match='best', features=['size']).data
    assert data.values.tolist() == [[.5, .5]]
    smooth = egg.analyze('accuracy', posgroup=POS, match='smooth', features=['size']).data
    spc = egg.analyze('spc', match='smooth', features=['size']).data.values[0]
    assert smooth.values[0] == pytest.approx([spc[:2].mean(), spc[2:].mean()])


def test_posgroup_errors():
    with pytest.raises(ValueError, match='one label per presentation position'):
        make_egg().analyze('accuracy', posgroup=['a', 'b'])
    for analysis in ['spc', 'pfr', 'lagcrp', 'fingerprint', 'temporal']:
        with pytest.raises(NotImplementedError, match='posgroup'):
            make_egg().analyze(analysis, posgroup=POS)


def test_posgroup_tidy():
    fegg = make_egg().analyze('accuracy', posgroup=POS)
    tidy = format2tidy(fegg.data, 'Subject', 'List', [0, 1], analysis='accuracy')
    assert list(tidy.columns) == ['Subject', 'List', 'Accuracy', 'Position group']
    assert tidy['Position group'].tolist() == ['start', 'end'] * 4
    assert tidy['Accuracy'].tolist() == [.5, .5, 1., .5, .5, 0., 0., 1.]
    # plain accuracy keeps its columns
    plain = format2tidy(make_egg().analyze('accuracy').data, 'Subject', 'List',
                        [0, 1], analysis='accuracy')
    assert list(plain.columns) == ['Subject', 'List', 'Accuracy']


# --------------------------------------------------------- counterbalancing

def test_listgroup_dict_expands():
    cb = {'cbs': [['x', 'y'], ['y', 'x']], 'subj_cb': [0, 1]}
    assert expand_listgroup(cb, 2, 2) == [['x', 'y'], ['y', 'x']]
    assert expand_listgroup(['a', 'b'], 2, 2) == ['a', 'b']
    assert expand_listgroup(None, 2, 2) is None
    nested = make_egg().analyze('accuracy', listgroup=[['x', 'y'], ['y', 'x']]).data
    by_dict = make_egg().analyze('accuracy', listgroup=cb).data
    pd.testing.assert_frame_equal(nested, by_dict)
    # subject 0: x = list 0 (.5), y = list 1 (.75); subject 1: y = list 0
    # (.25), x = list 1 (.5)
    assert by_dict.index.tolist() == [(0, 'x'), (0, 'y'), (1, 'y'), (1, 'x')]
    assert by_dict.values[:, 0].tolist() == [.5, .75, .25, .5]
    # in the egg
    egg = make_egg(listgroup=cb)
    assert egg.listgroup == [['x', 'y'], ['y', 'x']]
    pd.testing.assert_frame_equal(egg.analyze('accuracy').data, nested)
    assert egg.crack(subjects=[1]).listgroup == [['y', 'x']]
    # the same order for both subjects, three subjects of real data
    auto = quail.load_example_data('automatic').crack(subjects=[0, 1, 2])
    cb = {'cbs': [['early'] * 4 + ['late'] * 4, ['late'] * 4 + ['early'] * 4],
          'subj_cb': [0, 1, 0]}
    res = auto.analyze('accuracy', listgroup=cb).data
    full = auto.analyze('accuracy').data.values[:, 0].reshape(3, 8)
    assert res.loc[(1, 'late')].values[0] == pytest.approx(full[1, :4].mean())
    assert res.loc[(2, 'late')].values[0] == pytest.approx(full[2, 4:].mean())


@pytest.mark.parametrize('cb, message', [
    ({'cbs': [['x', 'y']], 'subj_cb': [0]}, 'one entry per subject'),
    ({'cbs': [['x', 'y', 'z']], 'subj_cb': [0, 0]}, 'one label per list'),
    ({'cbs': [['x', 'y']], 'subj_cb': [0, 1]}, 'counterbalancing orders'),
    ({'cbs': [['x', 'y']], 'subj_cb': [0, -1]}, 'counterbalancing orders'),
    ({'cbs': [['x', 'y']], 'subj_cb': [0, 'a']}, 'counterbalancing orders'),
    ({'cbs': [['x', 'y']]}, "'cbs'"),
    ({'cbs': [['x', 'y']], 'subj_cb': [0, 0], 'other': 1}, "'subj_cb'"),
])
def test_listgroup_dict_errors(cb, message):
    with pytest.raises(ValueError, match=message):
        make_egg().analyze('accuracy', listgroup=cb)
    with pytest.raises(ValueError, match=message):
        make_egg(listgroup=cb)


# ------------------------------------------------------------------ custom

def n_recalled(egg, bonus=0):
    # the function gets one list of one subject
    assert egg.n_subjects == 1 and egg.n_lists == 1
    assert egg.pres.shape[0] == 1 and egg.rec.shape[0] == 1
    return sum(isinstance(i, str) for i in egg.get_rec_items().values[0]) + bonus


def first_two(egg):
    items = [i for i in egg.get_rec_items().values[0] if isinstance(i, str)]
    return [len(items[0]), len(items) * 10]


def test_custom_analysis():
    # recalls per list: 2, 4, 1, 2
    fegg = quail.analyze(make_egg(), analysis=n_recalled)
    assert fegg.analysis == 'custom'
    assert fegg.meta == {'analysis_function': 'n_recalled'}
    assert fegg.data.values.tolist() == [[2.], [4.], [1.], [2.]]
    assert fegg.data.index.tolist() == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert fegg.data.index.names == ['Subject', 'List']
    same = quail.analyze(make_egg(), analysis='custom', analysis_function=n_recalled)
    pd.testing.assert_frame_equal(fegg.data, same.data)
    # extra keyword arguments go to the function
    fegg = make_egg().analyze(n_recalled, bonus=10)
    assert fegg.data.values.tolist() == [[12.], [14.], [11.], [12.]]
    # averaged over lists within list groups and subject groups
    fegg = make_egg().analyze(n_recalled, listgroup=['x', 'x'])
    assert fegg.data.values.tolist() == [[3.], [1.5]]
    fegg = make_egg().analyze(n_recalled, listgroup=['x', 'x'], subjgroup=['g', 'g'])
    assert fegg.data.values.tolist() == [[2.25]]
    # a sequence per list: [length of first recalled word, 10 * recalls]
    fegg = make_egg().analyze(first_two)
    assert fegg.data.values.tolist() == [[3., 20.], [1., 40.], [3., 10.], [1., 20.]]
    fegg = make_egg().analyze(first_two, listgroup=['x', 'x'])
    assert fegg.data.values.tolist() == [[2., 30.], [2., 15.]]
    # lambdas work too
    fegg = make_egg().analyze(lambda e: e.list_length)
    assert fegg.data.values.tolist() == [[4.]] * 4


def test_custom_analysis_matches_builtin_on_real_data():
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1])

    def acc(e):
        return quail.analyze(e, analysis='accuracy').data.values[0, 0]
    custom = egg.analyze(acc, listgroup=['a'] * 4 + ['b'] * 4).data
    builtin = egg.analyze('accuracy', listgroup=['a'] * 4 + ['b'] * 4).data
    np.testing.assert_allclose(custom.values, builtin.values)
    assert custom.index.tolist() == builtin.index.tolist()


def test_custom_analysis_errors():
    def ragged(egg):
        return [1] * n_recalled(egg)
    with pytest.raises(ValueError, match='different lengths'):
        make_egg().analyze(ragged)                       # across chunks
    with pytest.raises(ValueError, match='different lengths'):
        make_egg().analyze(ragged, listgroup=['x', 'x'])  # within a chunk
    with pytest.raises(ValueError, match='one-dimensional'):
        make_egg().analyze(lambda e: [[1, 2], [3, 4]])
    with pytest.raises(ValueError, match='number'):
        make_egg().analyze(lambda e: 'text')
    with pytest.raises(ValueError, match='analysis_function'):
        make_egg().analyze('custom')
    with pytest.raises(ValueError, match='analysis_function'):
        make_egg().analyze('accuracy', analysis_function=n_recalled)
    with pytest.raises(TypeError, match='bonus'):
        make_egg().analyze('accuracy', bonus=3)


# ------------------------------------------------- lists of eggs / analyses

def test_lists_of_eggs_and_analyses():
    egg1 = make_egg()
    egg2 = Egg(pres=[[['a', 'b', 'c']]], rec=[[['c', 'a']]])
    nested = quail.analyze([egg1, egg2], analysis=['accuracy', 'spc'])
    assert [len(row) for row in nested] == [2, 2]
    assert [[f.analysis for f in row] for row in nested] == [['accuracy', 'spc']] * 2
    for egg, row in zip([egg1, egg2], nested):
        for analysis, fegg in zip(['accuracy', 'spc'], row):
            pd.testing.assert_frame_equal(fegg.data, quail.analyze(egg, analysis=analysis).data)
    assert nested[1][1].data.values.tolist() == [[1., 0., 1.]]
    # a list for only one of the two: a flat list
    per_egg = quail.analyze([egg1, egg2], analysis='accuracy')
    assert [f.analysis for f in per_egg] == ['accuracy', 'accuracy']
    assert per_egg[1].data.values.tolist() == [[2 / 3]]
    per_analysis = egg1.analyze(['accuracy', 'spc', n_recalled])
    assert [f.analysis for f in per_analysis] == ['accuracy', 'spc', 'custom']
    assert per_analysis[1].data.shape == (4, 4)
    # other arguments apply to every entry
    grouped = quail.analyze(egg1, analysis=('accuracy', 'spc'), listgroup=['x', 'x'])
    assert [f.data.shape for f in grouped] == [(2, 1), (2, 4)]
    with pytest.raises(ValueError, match='Analysis not recognized'):
        quail.analyze([egg1, egg2], analysis=['accuracy', 'nonsense'])


# ----------------------------------------------------------------- summary

def test_friedegg_summary():
    fegg = make_egg().analyze('accuracy')
    before = fegg.data.copy()
    # all four rows: .5, .75, .25, .5 -> mean .5, sd sqrt(.125 / 3)
    s = fegg.summary()
    assert list(s.index) == ['mean', 'std', 'sem', 'count']
    assert list(s.columns) == list(fegg.data.columns)
    sd = np.sqrt(.125 / 3)
    assert s[0].tolist() == pytest.approx([.5, sd, sd / 2, 4])
    # subject means .625 and .375 -> sd sqrt(2 * .125**2), sem sd / sqrt(2)
    s = fegg.summary(by='Subject')
    sd = np.sqrt(2 * .125 ** 2)
    assert s[0].tolist() == pytest.approx([.5, sd, sd / np.sqrt(2), 2])
    # list means .375 and .625
    assert fegg.summary(by='List')[0].tolist() == pytest.approx([.5, sd, sd / np.sqrt(2), 2])
    assert fegg.summary(by=0).equals(fegg.summary(by='Subject'))
    pd.testing.assert_frame_equal(fegg.data, before)
    with pytest.raises(ValueError, match='by must be'):
        fegg.summary(by='nonsense')
    # renamed levels, several columns, NaN
    fegg = make_egg().analyze('accuracy', posgroup=POS, subjname='Person',
                              listname='Block')
    s = fegg.summary(by='Person')
    # start: subject means .75, .25; end: .5, .5
    assert s['start'].tolist() == pytest.approx([.5, np.sqrt(.125), .25, 2])
    assert s['end'].tolist() == pytest.approx([.5, 0, 0, 2])
    assert fegg.summary(by='Subject').equals(s)
    crp = make_egg().analyze('lagcrp').summary()
    assert crp.loc['count', 0] == 0 and np.isnan(crp.loc['mean', 0])
    assert np.isnan(crp.loc['std', 0])


def test_summary_real_data():
    fegg = quail.load_example_data('automatic').analyze('spc')
    s = fegg.summary(by='Subject')
    per_subject = fegg.data.groupby(level=0).mean()
    np.testing.assert_allclose(s.loc['mean'].values, per_subject.mean().values)
    np.testing.assert_allclose(s.loc['std'].values, per_subject.std(ddof=1).values)
    np.testing.assert_allclose(s.loc['sem'].values,
                               per_subject.std(ddof=1).values / np.sqrt(30))
    assert (s.loc['count'] == 30).all()
    assert (fegg.summary().loc['count'] == 240).all()


# ------------------------------------------- precision and distinctiveness

def vec_egg():
    events = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    pres = [[[{'item': 'e%d' % i, 'topics': v} for i, v in enumerate(events)]] * 2]
    pres = deepcopy(pres)
    rec = [[[{'item': 'r0', 'topics': [1, 0, 0]}],
            [{'item': 'r1', 'topics': [1, 2, 3]}, {'item': 'r2', 'topics': [3, 2, 1]}]]]
    return Egg(pres=pres, rec=rec)

# list 0: the recalled vector equals event 0: correlations 1, -.5, -.5.
#   precision 1; z-scores: mean 0, sd sqrt((1 + .25 + .25) / 3) = sqrt(.5),
#   largest 1 / sqrt(.5) = sqrt(2)
# list 1: [1, 2, 3] correlates -sqrt(3)/2, 0, sqrt(3)/2 with the events and
#   [3, 2, 1] the reverse: both have a best match of sqrt(3)/2 = .8660;
#   z-scores: mean 0, sd sqrt(2 * .75 / 3) = sqrt(.5), largest
#   .8660 / .7071 = sqrt(1.5)


def test_precision_and_distinctiveness_by_hand():
    egg = vec_egg()
    prec = quail.analyze(egg, analysis='precision')
    assert prec.analysis == 'precision'
    assert list(prec.data.columns) == ['topics']
    assert prec.data.values[:, 0] == pytest.approx([1.0, np.sqrt(3) / 2])
    dist = egg.analyze('distinctiveness')
    assert dist.analysis == 'distinctiveness'
    assert list(dist.data.columns) == ['topics']
    assert dist.data.values[:, 0] == pytest.approx([np.sqrt(2), np.sqrt(1.5)])
    # averaged over lists like the other analyses
    both = egg.analyze('distinctiveness', listgroup=['x', 'x']).data
    assert both.values[0, 0] == pytest.approx((np.sqrt(2) + np.sqrt(1.5)) / 2)
    # features= and distance=
    assert egg.analyze('precision', features='topics').data.equals(prec.data)
    by_dict = egg.analyze('precision', distance={'topics': 'correlation'}).data
    assert by_dict.equals(prec.data)
    # euclidean: similarity 1 - distance, plain mean.  list 0: best match is
    # at distance 0 -> 1
    eu = egg.analyze('precision', distance='euclidean').data.values[:, 0]
    assert eu[0] == pytest.approx(1.0)
    # [1,2,3] is closest to [0,0,1]: sqrt(1 + 4 + 4) = 3 -> 1 - 3 = -2
    assert eu[1] == pytest.approx(-2.0)
    # a list without recalls is NaN
    empty = Egg(pres=deepcopy(vec_egg().pres.values[:1].tolist()), rec=[[[]]])
    assert np.isnan(empty.analyze('precision', features=['topics']).data.values).all()
    with pytest.raises(ValueError, match='vectors'):
        Egg(pres=[[['a', 'b']]], rec=[[['a']]]).analyze('precision')


def test_precision_and_distinctiveness_match_reference_code():
    # the definitions in the code of Heusser, Fitzpatrick & Manning (2021),
    # applied to the bundled naturalistic data
    egg = quail.load_example_data('naturalistic')
    prec = egg.analyze('precision').data
    dist = egg.analyze('distinctiveness').data
    assert prec.shape == dist.shape == (17, 1)
    assert list(prec.columns) == list(dist.columns) == ['topics']
    for row in range(17):
        video = np.array([c['topics'] for c in egg.pres.values[row]])
        recall = np.array([c['topics'] for c in egg.rec.values[row]
                           if isinstance(c.get('item'), str) or not pd.isna(c.get('item'))])
        corrmat = 1 - cdist(video, recall, 'correlation')
        best = np.max(corrmat, 0)
        z = np.nanmean([0.5 * (np.log(1 + r) - np.log(1 - r)) for r in best])
        expected_prec = (np.exp(2 * z) - 1) / (np.exp(2 * z) + 1)
        expected_dist = zscore(corrmat, axis=0).max(axis=0).mean()
        assert prec.values[row, 0] == pytest.approx(expected_prec)
        assert dist.values[row, 0] == pytest.approx(expected_dist)
    assert ((prec.values > 0) & (prec.values < 1)).all()
    assert (dist.values > 1).all()
    tidy = format2tidy(prec.data if hasattr(prec, 'data') else prec, 'Subject',
                       'List', list(range(17)), analysis='precision')
    assert list(tidy.columns) == ['Subject', 'List', 'Precision', 'Feature']
    assert set(tidy['Feature']) == {'topics'}


def test_analysis_name_as_second_positional_argument():
    """quail.analyze(egg, 'spc') means analysis='spc', not subjgroup='spc'"""
    egg = quail.load_example_data('automatic')
    by_position = quail.analyze(egg, 'spc')
    by_keyword = quail.analyze(egg, analysis='spc')
    assert by_position.analysis == 'spc'
    assert by_position.get_data().equals(by_keyword.get_data())

    def n_presented(list_egg):
        return list_egg.pres.shape[1]
    assert quail.analyze(egg, n_presented).analysis == 'custom'


def test_empty_list_item_is_padding():
    """A recall cell {'item': []} (padding in some saved eggs) is not an item"""
    from quail.helpers import has_item
    assert not has_item({'item': []})
    assert not has_item({'item': np.array([])})
    assert has_item({'item': 'cat'})
    assert has_item({'item': 0})
