"""
Tests of the rebuilt example datasets 'frfr' and 'naturalistic'

Both files are built by scripts in scripts/ (make_frfr_egg.py,
make_naturalistic_egg.py) from their published sources. The expected values
come from those sources; their provenance is recorded in the JSON files under
tests/data/.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import quail

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')

FRFR_CONDITIONS = {
    'feature-rich': 67, 'reduced': 61, 'reduced (early)': 42,
    'reduced (late)': 41, 'category': 30, 'size': 30, 'length': 30,
    'first letter': 30, 'color': 31, 'location': 30, 'adaptive': 60,
}
AUTOMATIC_FEATURES = ['color', 'location', 'category', 'firstLetter', 'size',
                      'wordLength', 'temporal']


def _words(row):
    return [c['item'] for c in row
            if isinstance(c, dict) and isinstance(c.get('item'), (str, int, np.integer))
            and not isinstance(c.get('item'), bool)]


@pytest.fixture(scope='module')
def frfr():
    return quail.load_example_data('frfr')


@pytest.fixture(scope='module')
def naturalistic():
    return quail.load_example_data('naturalistic')


@pytest.fixture(scope='module')
def paper():
    with open(os.path.join(DATA, 'naturalistic_paper_results.json')) as f:
        return json.load(f)


# -- frfr ---------------------------------------------------------------------

def test_frfr_shape_and_features(frfr):
    assert (frfr.n_subjects, frfr.n_lists, frfr.list_length) == (452, 16, 16)
    assert frfr.pres.shape == (452 * 16, 16)
    # the same feature names as the 'automatic' data of the same experiments
    automatic = quail.load_example_data('automatic')
    assert sorted(frfr.feature_names) == sorted(automatic.feature_names)
    assert frfr.feature_names == AUTOMATIC_FEATURES
    assert frfr.dist_funcs == automatic.dist_funcs
    cell = frfr.pres.values[0][0]
    assert sorted(cell) == sorted(AUTOMATIC_FEATURES + ['item'])


def test_frfr_feature_values_have_one_case(frfr):
    cells = frfr.pres.values.ravel()
    categories = {c['category'] for c in cells}
    sizes = {c['size'] for c in cells}
    assert sizes == {'small', 'large'}
    assert all(c == c.upper() for c in categories)
    assert len(categories) == 15
    automatic = quail.load_example_data('automatic')
    assert categories == {c['category'] for c in automatic.pres.values.ravel()}


def test_frfr_conditions_and_list_labels(frfr):
    meta = frfr.meta
    assert len(meta['condition']) == 452 and len(meta['listgroup']) == 452
    assert pd.Series(meta['condition']).value_counts().to_dict() == FRFR_CONDITIONS
    adaptive = {'init', 'random', 'destabilize', 'stabilize'}
    for condition, labels in zip(meta['condition'], meta['listgroup']):
        assert len(labels) == 16
        if condition == 'adaptive':
            assert labels[:4] == ['init'] * 4
            assert set(labels) == adaptive
            assert all(labels[i] == labels[i - 1] for i in range(1, 16) if i % 4)
        else:
            assert labels == ['early'] * 8 + ['late'] * 8
    # every label is lower case
    for label in set(meta['condition']) | {x for l in meta['listgroup'] for x in l}:
        assert label == label.lower()
    assert '10.31234/osf.io/erzfp' in meta['reference']
    assert meta['source'][0] == 'exp1:0' and meta['source'][-1] == 'exp12:60'


def test_frfr_groups_can_be_passed_to_analyze(frfr):
    # some feature-rich (exp1) and some adaptive (exp11) subjects; crack keeps
    # the meta data of the whole egg, so their entries are taken from it
    subjects = list(range(60)) + list(range(331, 341))
    egg = frfr.crack(subjects=subjects)
    condition = [frfr.meta['condition'][s] for s in subjects]
    listgroup = [frfr.meta['listgroup'][s] for s in subjects]
    # the adaptive condition's subjects got different (counterbalanced) list
    # orders: analyze each subject by list label, then group by condition
    acc = egg.analyze('accuracy', listgroup=listgroup).data
    assert acc.shape == (40 + 60 * 2, 1)
    by_condition = acc.reset_index().assign(
        condition=lambda d: [condition[s] for s in d['Subject']])
    labels = by_condition.groupby('condition')['List'].apply(set).to_dict()
    assert labels == {'adaptive': {'init', 'random', 'destabilize', 'stabilize'},
                      'feature-rich': {'early', 'late'}}
    # feature-rich subjects have the same labels: they can be grouped too
    fr = frfr.crack(subjects=list(range(60)))
    grouped = fr.analyze('accuracy', subjgroup=condition[:60], listgroup=listgroup[:60]).data
    assert grouped.index.tolist() == [('feature-rich', 'early'), ('feature-rich', 'late')]
    np.testing.assert_allclose(
        grouped.values.ravel(),
        acc.loc[list(range(60))].groupby(level=1).mean().loc[['early', 'late']].values.ravel())


def test_frfr_equals_the_source(frfr):
    with open(os.path.join(DATA, 'frfr_source_words.json')) as f:
        source = json.load(f)['subjects']
    assert len(source) == 6
    for tag, expected in source.items():
        s = expected['subject']
        assert frfr.meta['source'][s] == tag
        for li in range(16):
            assert [c['item'] for c in frfr.pres.loc[(s, li)].values] == expected['presented'][li]
            # the empty strings of the file (empty transcript fields) are dropped
            want = [w for w in expected['recalled'][li] if w != '']
            assert _words(frfr.rec.loc[(s, li)].values) == want
        if expected['listgroup'] is not None:
            assert frfr.meta['listgroup'][s] == expected['listgroup']
    # two of the subjects have an empty recall in the file
    assert sum(w == '' for t in source.values() for l in t['recalled'] for w in l) == 2


def test_frfr_recalled_temporal_is_the_serial_position(frfr):
    for (s, li), row in list(frfr.rec.iterrows())[:400]:
        presented = [c['item'] for c in frfr.pres.loc[(s, li)].values]
        for c in row.values:
            word = c.get('item')
            if not isinstance(word, str):
                continue
            if word in presented:
                assert c['temporal'] == presented.index(word)
                assert c['category'] == frfr.pres.loc[(s, li)].values[presented.index(word)]['category']
            else:
                assert np.isnan(c['temporal'])


# -- naturalistic -------------------------------------------------------------

def test_naturalistic_shape_and_features(naturalistic):
    assert (naturalistic.n_subjects, naturalistic.n_lists, naturalistic.list_length) == (17, 1, 30)
    assert naturalistic.feature_names == ['topics', 'temporal']
    assert naturalistic.dist_funcs == {'topics': 'correlation', 'temporal': 'euclidean'}
    pres = naturalistic.pres.values
    assert all(c['topics'].shape == (100,) for c in pres.ravel())
    assert [c['item'] for c in pres[0]] == list(range(30))
    assert [c['temporal'] for c in pres[0]] == list(range(30))
    n_recalled = [len(_words(row)) for row in naturalistic.rec.values]
    assert min(n_recalled) == 10 and max(n_recalled) == 29
    assert '10.1038/s41562-021-01051-6' in naturalistic.meta['reference']
    assert '81f90b8afa6dd714b780208bd89d1f1a26159ff5' in naturalistic.meta['source']


def test_naturalistic_recalls_match_their_best_video_event(naturalistic):
    from scipy.spatial.distance import cdist
    video = np.array([c['topics'] for c in naturalistic.pres.values[0]])
    for row in naturalistic.rec.values:
        cells = [c for c in row if isinstance(c.get('topics'), np.ndarray)]
        recall = np.array([c['topics'] for c in cells])
        matched = np.argmax(1 - cdist(video, recall, 'correlation'), 0)
        assert [c['item'] for c in cells] == matched.tolist()
        assert [c['temporal'] for c in cells] == matched.tolist()


@pytest.mark.parametrize('analysis', ['pfr', 'spc'])
def test_naturalistic_reproduces_the_paper(naturalistic, paper, analysis):
    # the paper's call, without a distance: the egg's is 'correlation'
    got = naturalistic.analyze(analysis, match='best', features=['topics']).data
    assert got.shape == (17, 30)
    np.testing.assert_allclose(got.values.mean(axis=0), paper[analysis], atol=1e-6, rtol=0)
    np.testing.assert_allclose(got.values.mean(axis=0), paper[analysis + '_published_figure'],
                               atol=5e-6, rtol=0)
    explicit = naturalistic.analyze(analysis, match='best', features=['topics'],
                                    distance='correlation').data
    np.testing.assert_array_equal(got.values, explicit.values)
    euclidean = naturalistic.analyze(analysis, match='best', features=['topics'],
                                     distance='euclidean').data
    assert not np.allclose(got.values, euclidean.values)


@pytest.mark.parametrize('analysis', ['precision', 'distinctiveness'])
def test_naturalistic_precision_and_distinctiveness(naturalistic, paper, analysis):
    got = naturalistic.analyze(analysis, features=['topics']).data.values.ravel()
    np.testing.assert_allclose(got, paper[analysis], atol=1e-12, rtol=0)


# -- both ---------------------------------------------------------------------

@pytest.mark.parametrize('name', ['frfr', 'naturalistic'])
def test_saved_and_loaded_again(name, tmp_path):
    egg = quail.load_example_data(name).crack(subjects=[0, 1])
    path = str(tmp_path / (name + '.egg'))
    egg.save(path)
    again = quail.load_egg(path)
    assert again.meta == egg.meta
    assert again.dist_funcs == egg.dist_funcs
    assert [_words(r) for r in again.rec.values] == [_words(r) for r in egg.rec.values]
