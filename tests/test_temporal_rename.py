"""
The serial position feature is named 'temporal'

Development versions of quail after 0.2.2 named it 'Temporal'.  These tests check,
on real files, that data using the old name are converted when loaded or
made into an egg, that the old name is still accepted (with a
DeprecationWarning) wherever feature names are given, and that it is never
written.

The files in tests/data/dev030 were written by the development code
(scripts/make_dev030_eggs.py); truth.json holds the results that code
computed from them; truth.json['percentile_rank'] holds the results of the
clustering analyses ('fingerprint', 'temporal') computed from the same files
with the percentile-rank score of quail 0.3.0, which replaced the tie rule of
the development code.  The files in quail/data and tests/data/legacy are the
bundled example data and eggs written by quail 0.2.2.
"""
import json
import os
import warnings

import joblib   # (only files of this repository are read with joblib.load)
import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import quail
from quail.helpers import convert_old_temporal, old_temporal_alias
from quail.load import load_fegg

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.join(HERE, 'data', 'dev030')
LEGACY = os.path.join(HERE, 'data', 'legacy')
BUNDLED = os.path.join(os.path.dirname(quail.__file__), 'data')

with open(os.path.join(DEV, 'truth.json')) as f:
    TRUTH = json.load(f)
# clustering results under the current score (see the module docstring)
CURRENT = TRUTH['percentile_rank']


def cells(table):
    """The item dictionaries of a DataFrame or nested list of an egg"""
    if isinstance(table, pd.DataFrame):
        return [c for c in table.values.ravel() if isinstance(c, dict)]
    return [c for sub in table for lst in sub for c in lst if isinstance(c, dict)]


def keys(table):
    return set(k for c in cells(table) for k in c)


def renamed(columns):
    return ['temporal' if c == 'Temporal' else c for c in columns]


def assert_table(fegg, truth, columns=None):
    """A result equals the one the development code computed"""
    old = pd.DataFrame(truth['values'], columns=truth['columns'])
    if columns is None:
        columns = renamed(truth['columns'])
        old.columns = columns
    assert [str(c) for c in fegg.data.columns] == [str(c) for c in columns]
    np.testing.assert_array_equal(fegg.data.values.astype(float),
                                  old[columns].values)


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        yield


@pytest.fixture
def egg():
    return quail.Egg(
        pres=[[[{'item': 'cat', 'category': 'animal', 'size': 2},
                {'item': 'bus', 'category': 'vehicle', 'size': 9},
                {'item': 'dog', 'category': 'animal', 'size': 3},
                {'item': 'van', 'category': 'vehicle', 'size': 8}]]],
        rec=[[['dog', 'cat', 'van']]])


# -- the name ----------------------------------------------------------------

def test_new_egg_has_temporal_and_not_the_old_name(egg, no_warnings):
    assert egg.feature_names == ['category', 'size', 'temporal']
    assert egg.dist_funcs['temporal'] == 'euclidean'
    assert 'Temporal' not in egg.dist_funcs
    assert [c['temporal'] for c in egg.pres.values[0]] == [0, 1, 2, 3]
    assert [c['temporal'] for c in egg.rec.values[0]] == [2, 0, 3]
    assert 'Temporal' not in keys(egg.pres) | keys(egg.rec)
    fingerprint = egg.analyze('fingerprint')
    assert list(fingerprint.data.columns) == ['category', 'size', 'temporal']


def test_fingerprint_plot_labels_the_feature_temporal(egg):
    ax = egg.analyze('fingerprint').plot(show=False)
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    plt.close('all')
    assert labels == ['category', 'size', 'temporal']


# -- bundled example data ----------------------------------------------------

@pytest.mark.parametrize('name, in_file', [
    ('automatic', set()), ('manual', set()), ('naturalistic', {'temporal'}),
    ('cmr', {'Temporal'}), ('murd62', {'Temporal'}), ('frfr', {'temporal'})])
def test_bundled_data_is_converted_on_load(name, in_file, no_warnings):
    # what the file holds (the data files were not rewritten)
    saved = joblib.load(os.path.join(BUNDLED, name + '.egg'))
    assert keys(saved['pres']) & {'temporal', 'Temporal'} == in_file
    assert set(saved['dist_funcs']) & {'temporal', 'Temporal'} == in_file

    egg = quail.load_example_data(name)
    assert egg.feature_names[-1] == 'temporal' or name == 'naturalistic'
    assert 'temporal' in egg.feature_names and 'temporal' in egg.dist_funcs
    assert 'Temporal' not in egg.feature_names
    assert 'Temporal' not in egg.dist_funcs
    assert 'Temporal' not in keys(egg.pres) | keys(egg.rec)
    for row in egg.pres.values[:50]:
        shown = [c for c in row if 'temporal' in c]
        assert [c['temporal'] for c in shown] == list(range(len(shown)))
    assert quail.load(name).feature_names == egg.feature_names


def test_bundled_naturalistic_recalls_get_the_serial_position():
    """
    The file of the naturalistic data gives each recalled event the 'temporal'
    value of the presented (video) event it matches, which is also its
    'item'.  When the data are loaded, 'temporal' of a recalled event is the
    serial position of the presented event it is, as for any egg.
    """
    saved = joblib.load(os.path.join(BUNDLED, 'naturalistic.egg'))
    first = [c for c in saved['rec'][0][0] if 'temporal' in c]
    assert [c['temporal'] for c in first] == [c['item'] for c in first]
    assert [c['item'] for c in first] != list(range(len(first)))

    egg = quail.load_example_data('naturalistic')
    assert egg.feature_names == ['topics', 'temporal']
    for pres_row, rec_row in zip(egg.pres.values, egg.rec.values):
        position = {c['item']: c['temporal'] for c in pres_row}
        recalled = [c for c in rec_row if 'temporal' in c]
        assert len(recalled) > 0
        assert all(c['temporal'] == position[c['item']] for c in recalled)


# -- eggs saved by development versions of quail after 0.2.2 ------------------------

def test_dev_files_really_use_the_old_name():
    for name in ('words', 'automatic'):
        saved = joblib.load(os.path.join(DEV, name + '.egg'))
        assert 'Temporal' in keys(saved['pres']) and 'Temporal' in keys(saved['rec'])
        assert 'temporal' not in keys(saved['pres'])
        assert 'Temporal' in saved['dist_funcs']
    saved = joblib.load(os.path.join(DEV, 'naturalistic.egg'))
    assert {'temporal', 'Temporal'} <= keys(saved['pres'])
    assert {'temporal', 'Temporal'} <= set(saved['dist_funcs'])
    assert all(c['temporal'] == c['Temporal'] for c in cells(saved['pres']))
    assert any(c['temporal'] != c['Temporal'] for c in cells(saved['rec']))
    assert 'Temporal' in joblib.load(os.path.join(DEV, 'fingerprint.fegg'))['data'].columns
    assert TRUTH['automatic']['feature_names'][-1] == 'Temporal'


@pytest.mark.parametrize('loader', [quail.load, quail.load_egg])
@pytest.mark.parametrize('update', [True, False])
def test_dev_egg_is_converted(loader, update, no_warnings):
    egg = loader(os.path.join(DEV, 'automatic.egg'), update=update)
    assert egg.feature_names == renamed(TRUTH['automatic']['feature_names'])
    assert list(egg.dist_funcs) == ['category', 'color', 'firstLetter',
                                    'location', 'size', 'wordLength', 'temporal']
    assert 'Temporal' not in keys(egg.pres) | keys(egg.rec)
    # the key keeps its place among the features of an item
    assert list(egg.pres.iloc[0, 0])[-1] == 'temporal'
    for analysis in ('fingerprint', 'temporal'):
        assert_table(egg.analyze(analysis), CURRENT['automatic'][analysis])
    assert_table(egg.analyze('lagcrp'), TRUTH['automatic']['lagcrp'])


def test_dev_egg_of_words_is_converted(no_warnings):
    egg = quail.load_egg(os.path.join(DEV, 'words.egg'))
    assert egg.feature_names == ['temporal']
    assert [c['temporal'] for c in egg.rec.loc[(0, 0)].values[[0, 1, 3]]] == [1, 0, 2]
    assert np.isnan(egg.rec.loc[(0, 0)].values[2]['temporal'])   # 'goat'
    assert_table(egg.analyze('temporal'), CURRENT['words']['temporal'])
    assert_table(egg.analyze('spc'), TRUTH['words']['spc'])


@pytest.mark.parametrize('update', [True, False])
def test_dev_egg_pickled_whole_is_converted(update, no_warnings):
    egg = quail.load_egg(os.path.join(DEV, 'whole.egg'), update=update)
    assert egg.feature_names == ['temporal']
    assert list(egg.dist_funcs) == ['temporal']
    assert keys(egg.pres) == {'item', 'temporal'}
    assert keys(egg.rec) == {'item', 'temporal'}
    assert_table(egg.analyze('temporal'), CURRENT['words']['temporal'])


def test_dev_egg_with_both_names_keeps_one(no_warnings):
    """
    Both keys, equal in every presented item: one feature is kept.  The
    recalled items keep the value the development code used as the serial
    position ('Temporal'), so its results for that feature are unchanged.
    """
    truth = TRUTH['naturalistic']
    assert truth['feature_names'] == ['topics', 'temporal', 'Temporal']
    egg = quail.load_egg(os.path.join(DEV, 'naturalistic.egg'))
    assert egg.feature_names == ['topics', 'temporal']
    assert sorted(egg.dist_funcs) == ['temporal', 'topics']
    assert keys(egg.pres) == {'item', 'topics', 'temporal'}
    assert 'Temporal' not in keys(egg.rec)
    saved = joblib.load(os.path.join(DEV, 'naturalistic.egg'))
    assert ([c['temporal'] for c in cells(egg.rec) if 'temporal' in c]
            == [c['Temporal'] for c in cells(saved['rec']) if 'Temporal' in c])

    for result, kwargs in [('fingerprint', {}), ('fingerprint_best', {'match': 'best'})]:
        fegg = egg.analyze('fingerprint', **kwargs)
        current = CURRENT['naturalistic'][result]
        old = pd.DataFrame(current['values'], columns=current['columns'])
        assert list(fegg.data.columns) == ['topics', 'temporal']
        np.testing.assert_array_equal(fegg.data['topics'].values, old['topics'].values)
        np.testing.assert_array_equal(fegg.data['temporal'].values, old['temporal'].values)
    assert_table(egg.analyze('temporal', match='best'), CURRENT['naturalistic']['temporal_best'])
    assert_table(egg.analyze('accuracy', match='best', features=['topics']),
                 truth['accuracy_best_topics'])


def test_dev_fried_egg_is_converted(no_warnings):
    fegg = load_fegg(os.path.join(DEV, 'fingerprint.fegg'))
    assert_table(fegg, TRUTH['automatic']['fingerprint'])
    assert list(fegg.data.columns)[-1] == 'temporal'
    assert quail.load(os.path.join(DEV, 'fingerprint.fegg')).data.equals(fegg.data)
    ax = fegg.plot(show=False)
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    plt.close('all')
    assert labels[-1] == 'temporal' and 'Temporal' not in labels


def test_saving_writes_temporal(tmp_path, no_warnings):
    for name in ('words', 'automatic', 'naturalistic', 'whole'):
        egg = quail.load_egg(os.path.join(DEV, name + '.egg'))
        path = str(tmp_path / (name + '.egg'))
        egg.save(path)
        saved = joblib.load(path)
        assert 'temporal' in keys(saved['pres'])
        assert 'Temporal' not in keys(saved['pres']) | keys(saved['rec'])
        assert 'temporal' in saved['dist_funcs']
        assert 'Temporal' not in saved['dist_funcs']
        again = quail.load_egg(path)
        assert again.feature_names == egg.feature_names
    fegg = load_fegg(os.path.join(DEV, 'fingerprint.fegg'))
    fegg.save(str(tmp_path / 'fingerprint.fegg'))
    # the saved table is a dictionary of plain objects (no DataFrame: see
    # tests/test_fix_portable_fegg.py), with the column labels in a list
    saved = joblib.load(str(tmp_path / 'fingerprint.fegg'))
    columns = saved['data']['columns']['levels'][0]['labels']
    assert columns == list(fegg.data.columns)
    assert 'temporal' in columns
    assert 'Temporal' not in columns
    again = load_fegg(str(tmp_path / 'fingerprint.fegg'))
    assert 'temporal' in again.data.columns
    assert 'Temporal' not in again.data.columns


# -- eggs saved by quail 0.2.x (HDF5) ------------------------------------------

LEGACY_EGGS = ['words.egg', 'features.egg', 'arrays.egg', 'arrays_zlib.egg',
               'arrays_nocomp.egg', 'edge.egg', 'python2.egg']


@pytest.mark.parametrize('name', LEGACY_EGGS)
def test_legacy_egg_has_one_temporal_feature(name):
    """
    The files written by quail 0.2.2 have 'temporal' (python2.egg, a copy of
    an example egg of that version, has neither name) and never 'Temporal':
    the loaded egg has 'temporal' once, with the values of the file.
    """
    pytest.importorskip('h5py')
    pytest.importorskip('hdf5plugin')
    from quail.legacy import read_legacy_file, _bytes_to_text
    path = os.path.join(LEGACY, name)
    saved = _bytes_to_text(read_legacy_file(path))
    in_file = keys(saved['pres']) & {'temporal', 'Temporal'}
    assert in_file == (set() if name == 'python2.egg' else {'temporal'})

    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        egg = quail.load_egg(path)
    assert egg.feature_names.count('temporal') == 1
    assert 'Temporal' not in egg.feature_names
    assert 'Temporal' not in egg.dist_funcs
    assert 'Temporal' not in keys(egg.pres) | keys(egg.rec)
    for row in egg.pres.values:
        shown = [c for c in row if 'temporal' in c]
        assert [c['temporal'] for c in shown] == list(range(len(shown)))
    if in_file:
        assert ([c['temporal'] for c in cells(egg.rec) if 'temporal' in c]
                == [c['temporal'] for c in cells(saved['rec']) if 'temporal' in c])
    assert egg.analyze('temporal').data.shape[1] == 1


# -- both names in the items -------------------------------------------------

def items(**features):
    """Three presented items with the given features (one value per item)"""
    return [[[dict(item=word, **{k: v[i] for k, v in features.items()})
              for i, word in enumerate(['a', 'b', 'c'])]]]


def test_only_the_old_name_becomes_temporal(no_warnings):
    egg = quail.Egg(pres=items(Temporal=[0, 1, 2], size=[5, 6, 7]),
                    rec=[[[{'item': 'c', 'Temporal': 2, 'size': 7}, {'item': 'a'}]]])
    assert egg.feature_names == ['temporal', 'size']
    assert keys(egg.pres) == {'item', 'temporal', 'size'}
    assert [c['temporal'] for c in egg.rec.values[0]] == [2, 0]
    assert list(egg.dist_funcs) == ['temporal', 'size']


def test_old_name_is_converted_whatever_its_values(no_warnings):
    # a single key is the serial position feature, as in quail 0.2.x, where
    # an egg's own 'temporal' values were kept
    egg = quail.Egg(pres=items(Temporal=[10, 20, 30]), rec=[[['b']]])
    assert [c['temporal'] for c in egg.pres.values[0]] == [10, 20, 30]
    assert egg.rec.iloc[0, 0]['temporal'] == 20


def test_both_names_with_equal_values_keep_one(no_warnings):
    egg = quail.Egg(pres=items(temporal=[0, 1, 2], Temporal=[0, 1, 2]),
                    rec=[[[{'item': 'c', 'temporal': 0, 'Temporal': 2}, {'item': 'a'}]]])
    assert egg.feature_names == ['temporal']
    assert keys(egg.pres) == {'item', 'temporal'}
    assert list(egg.dist_funcs) == ['temporal']
    # the recalled item keeps the value it had under the old name
    assert [c['temporal'] for c in egg.rec.values[0]] == [2, 0]


def test_both_names_that_differ_keep_temporal_if_it_is_the_serial_position():
    with pytest.warns(UserWarning, match="'Temporal' values were dropped"):
        egg = quail.Egg(pres=items(temporal=[0, 1, 2], Temporal=[7, 8, 9]),
                        rec=[[[{'item': 'c', 'temporal': 2, 'Temporal': 9}]]])
    assert egg.feature_names == ['temporal']
    assert [c['temporal'] for c in egg.pres.values[0]] == [0, 1, 2]
    assert egg.rec.iloc[0, 0] == {'item': 'c', 'temporal': 2}


@pytest.mark.parametrize('temporal, old', [([5, 6, 7], [0, 1, 2]),
                                           ([2, 1, 0], [7, 8, 9])])
def test_both_names_that_differ_raise_otherwise(temporal, old):
    with pytest.raises(ValueError) as error:
        quail.Egg(pres=items(temporal=temporal, Temporal=old), rec=[[['a']]])
    assert "'temporal'" in str(error.value) and "'Temporal'" in str(error.value)


def test_dataframes_with_the_old_name_are_converted(no_warnings):
    index = pd.MultiIndex.from_tuples([(0, 0)], names=['Subject', 'List'])
    pres = pd.DataFrame([[{'item': 'a', 'Temporal': 0}, {'item': 'b', 'Temporal': 1}]],
                        index=index)
    rec = pd.DataFrame([[{'item': 'b', 'Temporal': 1}, None]], index=index)
    egg = quail.Egg(pres=pres, rec=rec)
    assert egg.feature_names == ['temporal']
    assert list(egg.dist_funcs) == ['temporal']
    assert egg.rec.iloc[0, 0] == {'item': 'b', 'temporal': 1}
    assert egg.analyze('temporal').data.shape == (1, 1)


def test_features_argument_with_the_old_name_is_converted(no_warnings):
    egg = quail.Egg(pres=[[['a', 'b']]], rec=[[['b']]],
                    features=[[[{'Temporal': 0, 'size': 1}, {'Temporal': 1, 'size': 2}]]])
    assert sorted(egg.feature_names) == ['size', 'temporal']
    assert 'Temporal' not in keys(egg.pres)


def test_features_that_differ_by_case_are_left_alone(no_warnings):
    egg = quail.Egg(pres=items(Category=['x', 'y', 'x'], category=['p', 'p', 'q'],
                               TEMPORAL=[3, 2, 1], Size=[1, 2, 3]),
                    rec=[[['b', 'a']]], dist_funcs={'Size': 'cityblock'})
    assert egg.feature_names == ['Category', 'category', 'TEMPORAL', 'Size', 'temporal']
    assert egg.dist_funcs['Size'] == 'cityblock'
    assert [c['TEMPORAL'] for c in egg.pres.values[0]] == [3, 2, 1]
    assert [c['temporal'] for c in egg.pres.values[0]] == [0, 1, 2]
    fegg = egg.analyze('fingerprint', features=['Category', 'category', 'Size'])
    assert list(fegg.data.columns) == ['Category', 'category', 'Size']


def test_convert_old_temporal_returns_dist_funcs_without_changing_them():
    given = {'size': 'euclidean', 'Temporal': 'cityblock'}
    pres = items(Temporal=[0, 1, 2], size=[1, 2, 3])
    out = convert_old_temporal(pres, [[[]]], given)
    assert out == {'size': 'euclidean', 'temporal': 'cityblock'}
    assert list(out) == ['size', 'temporal']
    assert given == {'size': 'euclidean', 'Temporal': 'cityblock'}
    both = {'temporal': 'euclidean', 'Temporal': 'cityblock'}
    assert convert_old_temporal([[[]]], [[[]]], both) == {'temporal': 'euclidean'}
    assert convert_old_temporal([[[]]], [[[]]], None) is None


# -- the old name in arguments -------------------------------------------------

OLD_NAME = "'Temporal'.*deprecated.*Use 'temporal'"


def test_analyze_features_accepts_the_old_name(egg):
    new = egg.analyze('fingerprint', features=['size', 'temporal'])
    with pytest.warns(DeprecationWarning, match=OLD_NAME) as record:
        old = egg.analyze('fingerprint', features=['size', 'Temporal'])
    assert record[0].filename == __file__      # points at the caller
    assert list(old.data.columns) == ['size', 'temporal']
    assert old.data.equals(new.data)
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        one = quail.analyze(egg, analysis='fingerprint', features='Temporal')
    assert list(one.data.columns) == ['temporal']
    assert one.data['temporal'].equals(new.data['temporal'])


def test_analyze_distance_dictionary_accepts_the_old_name(egg):
    new = egg.analyze('fingerprint', distance={'temporal': 'cityblock'})
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        old = egg.analyze('fingerprint', distance={'Temporal': 'cityblock'})
    assert old.data.equals(new.data)


def test_egg_dist_funcs_accept_the_old_name():
    words = dict(pres=[[['a', 'b', 'c']]], rec=[[['c', 'a']]])
    with pytest.warns(DeprecationWarning, match=OLD_NAME) as record:
        egg = quail.Egg(dist_funcs={'Temporal': 'cityblock'}, **words)
    assert record[0].filename == __file__
    assert egg.dist_funcs == {'temporal': 'cityblock'}

    # set by hand on an egg: converted (with the warning) when it is analyzed
    egg = quail.Egg(**words)
    del egg.dist_funcs['temporal']
    egg.dist_funcs['Temporal'] = 'cityblock'
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        result = egg.analyze('temporal')
    assert egg.dist_funcs == {'temporal': 'cityblock'}
    assert result.data.equals(quail.Egg(**words).analyze('temporal').data)


def test_get_features_accept_the_old_name(egg):
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        pres = egg.get_pres_features('Temporal')
    assert pres.iloc[0, 2] == {'temporal': 2}
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        egg.get_rec_features(['Temporal'])


def test_fingerprint_class_accepts_the_old_name(egg):
    new = quail.Fingerprint(init=egg, features=['size', 'temporal'])
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        old = quail.Fingerprint(init=egg, features=['size', 'Temporal'])
    assert old.get_features() == ['size', 'temporal']
    np.testing.assert_array_equal(old.state, new.state)
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        named = quail.Fingerprint(state=pd.Series([.2, .9], index=['size', 'Temporal']))
    assert named.features == ['size', 'temporal']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert quail.Fingerprint(init=egg).features == ['category', 'size', 'temporal']


def test_optimal_presenter_accepts_the_old_name(egg):
    one_list = egg.crack(subjects=[0], lists=[0])
    weights = [0., 0., 1.]
    np.random.seed(3)
    new = quail.OptimalPresenter(strategy='stabilize', features=['category', 'size', 'temporal']
                                 ).order(one_list, method='permute', nperms=20, fingerprint=weights)
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        presenter = quail.OptimalPresenter(strategy='stabilize',
                                           features=['category', 'size', 'Temporal'])
    assert presenter.get_params('fingerprint').features == ['category', 'size', 'temporal']
    np.random.seed(3)
    old = presenter.order(one_list, method='permute', nperms=20, fingerprint=weights)
    assert old.get_pres_items().values.tolist() == new.get_pres_items().values.tolist()

    # feature names set by hand on a fingerprint
    fingerprint = quail.Fingerprint(state=np.array(weights))
    fingerprint.features = ['category', 'size', 'Temporal']
    np.random.seed(3)
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        by_hand = quail.OptimalPresenter(strategy='stabilize', fingerprint=fingerprint
                                         ).order(one_list, method='permute', nperms=20)
    assert by_hand.get_pres_items().values.tolist() == new.get_pres_items().values.tolist()


def test_plot_order_accepts_the_old_name(egg):
    fegg = egg.analyze('fingerprint')
    with pytest.warns(DeprecationWarning, match=OLD_NAME):
        ax = fegg.plot(order=['Temporal', 'size', 'category'], show=False)
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    plt.close('all')
    assert labels == ['temporal', 'size', 'category']


def test_old_temporal_alias_leaves_everything_else_alone():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert old_temporal_alias(None) is None
        assert old_temporal_alias('temporal') == 'temporal'
        assert old_temporal_alias('TEMPORAL') == 'TEMPORAL'
        names = ['Category', 'category', 'temporal']
        assert old_temporal_alias(names) is names
        # both names given: the caller means two features
        both = ['temporal', 'Temporal']
        assert old_temporal_alias(both) is both
        assert old_temporal_alias('euclidean', 'distance') == 'euclidean'
        function = lambda a, b: 0
        assert old_temporal_alias(function, 'distance') is function
    given = ['size', 'Temporal']
    with pytest.warns(DeprecationWarning):
        assert old_temporal_alias(given) == ['size', 'temporal']
    assert given == ['size', 'Temporal']
    with pytest.warns(DeprecationWarning):
        assert old_temporal_alias(('Temporal',)) == ('temporal',)
