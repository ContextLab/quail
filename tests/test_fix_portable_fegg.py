"""Saved eggs and fried eggs load with every supported version of pandas.

FriedEgg.save used to pickle the DataFrame of results.  A pickled DataFrame
can only be read by a pandas that knows the classes inside it: pandas 2 fails
on the text labels of a DataFrame pickled by pandas 3 (NotImplementedError:
StringDtype), so a fried egg saved with pandas 3 could not be loaded with
pandas 2.  FriedEgg.save now writes plain Python objects and numpy arrays
only, and quail.load rebuilds the DataFrame.

The files in tests/data/portable were written by scripts/make_portable_fixtures.py,
once with pandas 2 (pandas2_*) and once with pandas 3 (pandas3_*): every test
of them runs for both sets, with whichever pandas runs the tests.
"""
import json
import math
import os

import joblib
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

import quail
from quail.egg import FEGG_FORMAT_VERSION
from quail.load import load_fegg

HERE = os.path.dirname(os.path.abspath(__file__))
PORTABLE = os.path.join(HERE, 'data', 'portable')
PANDAS_MAJOR = int(pd.__version__.split('.')[0])


# -- what is compared ------------------------------------------------------------

def plain(value):
    """A value as JSON holds it: NaN and missing values are null"""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return str(value)


def labels(index):
    values = index.tolist()
    kinds = sorted({type(v).__name__ for label in values
                    for v in (label if isinstance(label, tuple) else (label,))})
    return {'names': plain(list(index.names)), 'labels': plain(values),
            'types': kinds}


def kind(dtype):
    if isinstance(dtype, np.dtype) and dtype.kind in 'biuf':
        return str(dtype)
    return 'text or object'


def table(frame):
    return {'index': labels(frame.index), 'columns': labels(frame.columns),
            'kinds': [kind(d) for d in frame.dtypes],
            'values': plain(frame.values.tolist())}


def fried(fegg):
    return {'analysis': fegg.analysis, 'list_length': plain(fegg.list_length),
            'n_lists': plain(fegg.n_lists), 'n_subjects': plain(fegg.n_subjects),
            'position': plain(fegg.position), 'date_created': fegg.date_created,
            'meta': plain(fegg.meta), 'data': table(fegg.data)}


def whole_egg(egg):
    return {'pres': plain(egg.pres.values.tolist()),
            'rec': plain(egg.rec.values.tolist()),
            'index': labels(egg.pres.index),
            'feature_names': list(egg.feature_names),
            'dist_funcs': plain(egg.dist_funcs),
            'meta': plain(egg.meta),
            'subjgroup': plain(egg.subjgroup), 'listgroup': plain(egg.listgroup),
            'times': {name: plain(getattr(egg, 'get_' + name)().values.tolist())
                      for name in ('pres_onsets', 'pres_offsets',
                                   'rec_onsets', 'rec_offsets')}}


def pandas_objects(saved, path='file'):
    """Where a saved object holds anything that pandas defines"""
    found = []
    module = type(saved).__module__ or ''
    if module == 'pandas' or module.startswith('pandas.'):
        found.append(path + ': ' + type(saved).__name__)
    elif isinstance(saved, dict):
        for key, value in saved.items():
            found += pandas_objects(key, path + ' key ' + repr(key))
            found += pandas_objects(value, path + '[' + repr(key) + ']')
    elif isinstance(saved, (list, tuple, set, frozenset)):
        for i, value in enumerate(saved):
            found += pandas_objects(value, path + '[' + str(i) + ']')
    elif isinstance(saved, np.ndarray):
        if saved.dtype.kind not in 'biufcmMUS':
            assert saved.dtype == object, path + ': dtype ' + str(saved.dtype)
            for i, value in enumerate(saved.ravel().tolist()):
                found += pandas_objects(value, path + '[' + str(i) + ']')
    elif isinstance(saved, np.generic):
        pass
    else:
        # nothing else belongs in a file: plain Python values only
        assert saved is None or isinstance(saved, (str, bytes, bool, int, float, complex)), \
            path + ': ' + type(saved).__name__
    return found


def assert_same_frame(loaded, original):
    """Values, dtypes, index names and levels, and the types of the labels"""
    pd.testing.assert_frame_equal(loaded, original, check_exact=True,
                                  check_index_type='equiv',
                                  check_column_type='equiv', check_names=True)
    assert list(loaded.dtypes) == list(original.dtypes)
    assert loaded.index.nlevels == original.index.nlevels
    assert list(loaded.index.names) == list(original.index.names)
    assert loaded.index.tolist() == original.index.tolist()
    assert loaded.columns.tolist() == original.columns.tolist()
    for index, other in ((loaded.index, original.index),
                         (loaded.columns, original.columns)):
        assert type(index) is type(other)
        for i in range(index.nlevels):
            mine, theirs = index.get_level_values(i), other.get_level_values(i)
            assert mine.dtype == theirs.dtype
            assert [type(v) for v in mine.tolist()] == [type(v) for v in theirs.tolist()]


# -- the eggs of the tests -------------------------------------------------------

def make_egg():
    """Two subjects, two lists of four words with features and times"""
    words = [[['cat', 'dog', 'pear', 'plum'], ['oak', 'elm', 'red', 'blue']],
             [['ant', 'bee', 'gold', 'iron'], ['sun', 'moon', 'one', 'two']]]
    category = [[['animal', 'animal', 'fruit', 'fruit'], ['tree', 'tree', 'color', 'color']],
                [['insect', 'insect', 'metal', 'metal'], ['sky', 'sky', 'number', 'number']]]
    pres = [[[{'item': w, 'category': c, 'length': len(w), 'vector': [float(len(w)), float(i)]}
              for i, (w, c) in enumerate(zip(ws, cs))]
             for ws, cs in zip(sub_w, sub_c)]
            for sub_w, sub_c in zip(words, category)]
    rec = [[['dog', 'cat', 'plum'], ['blue', 'red', 'oak', 'elm']],
           [['gold', 'ant', 'wasp', 'bee'], ['two']]]
    rec_onsets = [[[1.0, 2.5, 6.25], [0.5, 1.5, 4.0, 4.75]],
                  [[2.0, 3.0, 3.5, 9.0], [7.125]]]
    rec_offsets = [[[1.5, 3.0, 7.0], [1.0, 2.0, 4.5, 5.5]],
                   [[2.5, 3.25, 4.0, 9.5], [8.0]]]
    pres_onsets = [[[0.0, 2.0, 4.0, 6.0]] * 2] * 2
    pres_offsets = [[[1.5, 3.5, 5.5, 7.5]] * 2] * 2
    return quail.Egg(pres=pres, rec=rec, rec_onsets=rec_onsets,
                     rec_offsets=rec_offsets, pres_onsets=pres_onsets,
                     pres_offsets=pres_offsets,
                     dist_funcs={'category': 'match', 'length': 'euclidean',
                                 'vector': 'euclidean'},
                     meta={'experiment': 'portable', 'session': 3,
                           'rates': [0.5, 1.5]},
                     subjgroup=['young', 'old'], listgroup=['early', 'late'])


def n_recalled(egg):
    """A custom analysis: the number of recalled items of one list"""
    return [sum(1 for item in egg.get_rec_items().values.ravel()
                if isinstance(item, str))]


def ungrouped(egg):
    """The items of an egg without its groups: the rows of the results are
    then labeled by the numbers of the subjects and of the lists"""
    return quail.Egg(pres=egg.get_pres_items().values.reshape(2, 2, 4).tolist(),
                     rec=[[[w for w in lst if isinstance(w, str)] for lst in sub]
                          for sub in egg.get_rec_items().values.reshape(2, 2, -1).tolist()])


ANALYSES = {
    'accuracy': lambda egg: egg.analyze('accuracy'),
    'accuracy by list': lambda egg: ungrouped(egg).analyze('accuracy'),
    'spc': lambda egg: egg.analyze('spc'),
    'pfr': lambda egg: egg.analyze('pfr'),
    'lagcrp': lambda egg: egg.analyze('lagcrp'),
    'lagcrp by list': lambda egg: ungrouped(egg).analyze('lagcrp'),
    'fingerprint, listgroup': lambda egg: egg.analyze(
        'fingerprint', listgroup=['first', 'second'],
        features=['category', 'length', 'temporal']),
    'temporal': lambda egg: egg.analyze('temporal'),
    'custom': lambda egg: egg.analyze(n_recalled),
    'irt': lambda egg: egg.analyze('irt'),
    'lagcrl': lambda egg: egg.analyze('lagcrl'),
}


def mixed_frame():
    return pd.DataFrame(
        {'word': ['cat', 'dog', None], 3: [1, 2, 3], 'seen': [True, False, True],
         'rate': [0.25, float('nan'), 2.0], 'notes': [[1, 2], {'k': 'v'}, 'text']},
        index=pd.MultiIndex.from_tuples([('young', 0), ('young', 1), ('old', 0)],
                                        names=['Group', 'Run']))


# -- (a) round trips -------------------------------------------------------------

@pytest.mark.parametrize('name', sorted(ANALYSES))
def test_fried_egg_round_trip(name, tmp_path):
    fegg = ANALYSES[name](make_egg())
    assert isinstance(fegg.data, pd.DataFrame) and fegg.data.size
    fegg.meta = {'note': name, 'numbers': [1, 2.5], 'nested': {'a': None}}
    path = str(tmp_path / 'result.fegg')
    fegg.save(path)
    for loaded in (quail.load(path), load_fegg(path)):
        assert isinstance(loaded, quail.FriedEgg)
        assert_same_frame(loaded.data, fegg.data)
        for field in ('analysis', 'list_length', 'n_lists', 'n_subjects',
                      'position', 'date_created', 'meta'):
            assert getattr(loaded, field) == getattr(fegg, field), field
        assert not hasattr(loaded, 'format_version')
        assert not hasattr(loaded, 'written_by')
    # saved again, the loaded result gives the same file contents
    again = str(tmp_path / 'again.fegg')
    loaded.save(again)
    assert_same_frame(quail.load(again).data, fegg.data)


def test_labels_keep_their_types(tmp_path):
    egg = make_egg()
    spc = egg.analyze('spc')
    spc.save(str(tmp_path / 'spc.fegg'))
    loaded = quail.load(str(tmp_path / 'spc.fegg')).data
    assert loaded.columns.tolist() == [0, 1, 2, 3]
    assert all(type(c) is int for c in loaded.columns.tolist())
    assert loaded.columns.dtype == spc.data.columns.dtype == np.dtype('int64')
    assert loaded.index.names == ['Subject', 'List']
    assert loaded.index.tolist() == [('young', 'early'), ('young', 'late'),
                                     ('old', 'early'), ('old', 'late')]
    assert all(type(v) is str for label in loaded.index.tolist() for v in label)
    assert all(d == np.dtype('float64') for d in loaded.dtypes)

    lagcrp = egg.analyze('lagcrp')
    lagcrp.save(str(tmp_path / 'lagcrp.fegg'))
    loaded = quail.load(str(tmp_path / 'lagcrp.fegg')).data
    assert loaded.columns.tolist() == list(range(-4, 5))
    assert all(type(c) is int for c in loaded.columns.tolist())

    by_list = ungrouped(egg).analyze('accuracy')
    by_list.save(str(tmp_path / 'by_list.fegg'))
    loaded = quail.load(str(tmp_path / 'by_list.fegg')).data
    assert loaded.index.tolist() == by_list.data.index.tolist()
    assert all(type(v) is int for label in loaded.index.tolist() for v in label)
    assert [level.dtype for level in loaded.index.levels] == \
        [level.dtype for level in by_list.data.index.levels]

    fingerprint = egg.analyze('fingerprint', features=['category', 'length', 'temporal'])
    fingerprint.save(str(tmp_path / 'fingerprint.fegg'))
    loaded = quail.load(str(tmp_path / 'fingerprint.fegg')).data
    assert loaded.columns.tolist() == ['category', 'length', 'temporal']
    assert all(type(c) is str for c in loaded.columns.tolist())
    assert loaded.columns.dtype == fingerprint.data.columns.dtype


def test_table_of_several_dtypes_round_trip(tmp_path):
    frame = mixed_frame()
    fegg = quail.FriedEgg(data=frame, analysis='mixed', list_length=3,
                          n_lists=2, n_subjects=2, position=1,
                          meta={'note': 'several dtypes'})
    path = str(tmp_path / 'mixed.fegg')
    fegg.save(path)
    loaded = quail.load(path)
    assert_same_frame(loaded.data, frame)
    assert loaded.data.columns.tolist() == ['word', 3, 'seen', 'rate', 'notes']
    assert [type(c) for c in loaded.data.columns.tolist()] == [str, int, str, str, str]
    assert loaded.data[3].dtype == np.dtype('int64')
    assert loaded.data['seen'].dtype == np.dtype('bool')
    assert loaded.data['rate'].dtype == np.dtype('float64')
    assert loaded.data['notes'].tolist() == [[1, 2], {'k': 'v'}, 'text']
    assert loaded.data['word'].tolist()[:2] == ['cat', 'dog']
    assert pd.isna(loaded.data['word'].tolist()[2])
    assert math.isnan(loaded.data['rate'].tolist()[1])
    assert (loaded.list_length, loaded.n_lists, loaded.n_subjects, loaded.position) == (3, 2, 2, 1)
    assert loaded.meta == {'note': 'several dtypes'}
    assert pandas_objects(joblib.load(path)) == []


@pytest.mark.parametrize('frame', [
    pd.DataFrame({'a': [1.5, 2.5]}),                                  # RangeIndex
    pd.DataFrame({'a': [1, 2]}, index=pd.Index([10, 20], name='id')),
    pd.DataFrame({'a': [1, 2]}, index=pd.Index([0.5, 1.5])),
    pd.DataFrame({'a': [1, 2]}, index=pd.Index(['x', 'y'], name='label')),
    pd.DataFrame(np.arange(6.0).reshape(2, 3),
                 columns=pd.MultiIndex.from_tuples([('u', 1), ('u', 2), ('v', 1)],
                                                   names=['outer', 'inner'])),
    pd.DataFrame({'a': []}, dtype=float),                             # no rows
    pd.DataFrame(index=pd.Index([0, 1], name='id')),                  # no columns
    pd.DataFrame(np.ones((2, 2)), columns=['same', 'same']),          # repeated labels
    pd.DataFrame({'n': np.array([1, 2], dtype='int32'),
                  'u': np.array([1, 2], dtype='uint8'),
                  'f': np.array([1, 2], dtype='float32')}),
], ids=['range index', 'named integer index', 'float index', 'text index',
        'two-level columns', 'no rows', 'no columns', 'repeated column labels',
        'narrow dtypes'])
def test_other_tables_round_trip(frame, tmp_path):
    path = str(tmp_path / 'table.fegg')
    quail.FriedEgg(data=frame, analysis='custom').save(path)
    assert pandas_objects(joblib.load(path)) == []
    loaded = quail.load(path).data
    assert_same_frame(loaded, frame)
    assert loaded.shape == frame.shape


def test_extension_columns_are_saved_as_plain_values(tmp_path):
    """Nullable integers and categories are saved as Python values (None for
    a missing value) and come back as object columns: no pandas extension
    dtype is written to the file."""
    frame = pd.DataFrame({'count': pd.array([1, None, 3], dtype='Int64'),
                          'group': pd.Categorical(['u', 'v', 'u'])})
    path = str(tmp_path / 'extension.fegg')
    quail.FriedEgg(data=frame, analysis='custom').save(path)
    saved = joblib.load(path)
    assert pandas_objects(saved) == []
    assert saved['data']['values'] == [[1, None, 3], ['u', 'v', 'u']]
    loaded = quail.load(path).data
    assert loaded['count'].tolist() == [1, None, 3]
    assert loaded['group'].tolist() == ['u', 'v', 'u']
    assert loaded['count'].dtype == object


def test_data_that_is_not_a_table_is_saved_as_it_is(tmp_path):
    for data in ([1, 2, 3], {'values': [1, 2]}, None):
        path = str(tmp_path / 'other.fegg')
        quail.FriedEgg(data=data, analysis='dummy').save(path)
        assert joblib.load(path)['data'] == data
        assert quail.load(path).data == data


def test_egg_round_trip(tmp_path):
    egg = make_egg()
    path = str(tmp_path / 'timed.egg')
    egg.save(path)
    for loaded in (quail.load(path), quail.load_egg(path),
                   quail.load_egg(path, update=False)):
        assert whole_egg(loaded) == whole_egg(egg)
        assert loaded.meta == egg.meta
        assert loaded.dist_funcs == egg.dist_funcs
        assert loaded.feature_names == egg.feature_names
        for name in ('pres', 'rec', 'pres_onsets', 'pres_offsets',
                     'rec_onsets', 'rec_offsets'):
            mine, theirs = getattr(loaded, name), getattr(egg, name)
            assert mine.index.names == theirs.index.names
            assert mine.index.tolist() == theirs.index.tolist()
            assert mine.columns.tolist() == theirs.columns.tolist()
            assert list(mine.dtypes) == list(theirs.dtypes)
        pd.testing.assert_frame_equal(loaded.get_rec_onsets(), egg.get_rec_onsets())
        pd.testing.assert_frame_equal(loaded.get_pres_offsets(), egg.get_pres_offsets())
        # features keep their types: text, integers, lists of floats
        cell = loaded.pres.values.tolist()[0][2]
        assert cell['item'] == 'pear' and type(cell['item']) is str
        assert cell['length'] == 4 and type(cell['length']) is int
        assert cell['vector'] == [4.0, 2.0]
        assert cell['temporal'] == 2
        for analysis in ('accuracy', 'fingerprint', 'irt'):
            pd.testing.assert_frame_equal(loaded.analyze(analysis).data,
                                          egg.analyze(analysis).data)


# -- (b) nothing of pandas in the files ------------------------------------------

@pytest.mark.parametrize('name', sorted(ANALYSES))
def test_saved_fried_egg_holds_no_pandas_object(name, tmp_path):
    fegg = ANALYSES[name](make_egg())
    path = str(tmp_path / 'result.fegg')
    fegg.save(path)
    saved = joblib.load(path)
    assert pandas_objects(saved) == []
    assert type(saved) is dict
    assert sorted(saved) == ['analysis', 'data', 'date_created', 'format_version',
                             'list_length', 'meta', 'n_lists', 'n_subjects',
                             'position', 'written_by']
    assert saved['format_version'] == FEGG_FORMAT_VERSION == 2
    assert saved['written_by']['pandas'] == pd.__version__
    assert saved['written_by']['numpy'] == np.__version__
    assert saved['written_by']['quail'] == quail.__version__
    data = saved['data']
    assert type(data) is dict
    assert sorted(data) == ['columns', 'dtypes', 'index', 'quail_table', 'values']
    # one numpy array of floats per column, labels in lists of Python values
    assert type(data['values']) is list and len(data['values']) == fegg.data.shape[1]
    for column, original in zip(data['values'], fegg.data.to_numpy().T):
        assert type(column) is np.ndarray and column.dtype == np.dtype('float64')
        assert np.array_equal(column, original, equal_nan=True)
    assert data['dtypes'] == ['float64'] * fegg.data.shape[1]
    assert data['index']['kind'] == 'multi'
    assert data['index']['names'] == ['Subject', 'List']
    for level, expected in zip(data['index']['levels'],
                               zip(*fegg.data.index.tolist())):
        assert type(level['labels']) is list
        assert level['labels'] == list(expected)
        assert all(type(v) in (int, str) for v in level['labels'])
    if isinstance(fegg.data.columns, pd.RangeIndex):
        # positions 0, 1, 2, ...: saved as (start, stop, step)
        assert data['columns']['kind'] == 'range'
        columns = fegg.data.columns
        assert data['columns']['range'] == (columns.start, columns.stop, columns.step)
        assert list(range(*data['columns']['range'])) == columns.tolist()
        assert all(type(v) is int for v in data['columns']['range'])
    else:
        assert data['columns']['kind'] == 'flat'
        saved_labels = data['columns']['levels'][0]['labels']
        assert saved_labels == fegg.data.columns.tolist()
        assert all(type(v) in (int, str) for v in saved_labels)
    assert data['columns']['names'] == [None]


def test_saved_egg_holds_no_pandas_object(tmp_path):
    path = str(tmp_path / 'timed.egg')
    make_egg().save(path)
    saved = joblib.load(path)
    assert type(saved) is dict
    assert pandas_objects(saved) == []
    for dataset in ('automatic', 'naturalistic'):
        path = str(tmp_path / (dataset + '.egg'))
        quail.load_example_data(dataset).save(path)
        assert pandas_objects(joblib.load(path)) == []


@pytest.mark.parametrize('dataset', ['automatic', 'manual', 'naturalistic',
                                     'cmr', 'murd62', 'frfr'])
def test_bundled_eggs_hold_no_pandas_object(dataset):
    path = os.path.join(os.path.dirname(quail.__file__), 'data', dataset + '.egg')
    saved = joblib.load(path)
    assert type(saved) is dict
    assert pandas_objects(saved) == []


# -- (c) files written with pandas 2 and with pandas 3 ---------------------------

WRITERS = ['pandas2', 'pandas3']
FEGGS = ['accuracy', 'spc', 'lagcrp', 'fingerprint', 'irt', 'custom', 'mixed']


def truth_of(writer):
    with open(os.path.join(PORTABLE, writer + '_truth.json')) as f:
        return json.load(f)


@pytest.mark.parametrize('writer', WRITERS)
def test_fixtures_were_written_by_the_named_pandas(writer):
    truth = truth_of(writer)
    assert truth['written_by']['pandas'].split('.')[0] == writer[-1]
    for name in FEGGS:
        saved = joblib.load(os.path.join(PORTABLE, writer + '_' + name + '.fegg'))
        assert saved['written_by']['pandas'] == truth['written_by']['pandas']
        assert saved['format_version'] == 2
        assert pandas_objects(saved) == []
    assert pandas_objects(joblib.load(os.path.join(PORTABLE, writer + '_timed.egg'))) == []


@pytest.mark.parametrize('name', FEGGS)
@pytest.mark.parametrize('writer', WRITERS)
def test_fried_egg_of_either_pandas_loads(writer, name):
    truth = truth_of(writer)[name + '.fegg']
    path = os.path.join(PORTABLE, writer + '_' + name + '.fegg')
    for loaded in (quail.load(path), load_fegg(path)):
        assert isinstance(loaded.data, pd.DataFrame)
        assert fried(loaded) == truth
        # the labels are what the running pandas makes of them
        rebuilt = pd.DataFrame(loaded.data.values.tolist(),
                               index=pd.MultiIndex.from_tuples(
                                   loaded.data.index.tolist(),
                                   names=loaded.data.index.names),
                               columns=loaded.data.columns.tolist())
        assert loaded.data.columns.dtype == rebuilt.columns.dtype
        assert [l.dtype for l in loaded.data.index.levels] == \
            [l.dtype for l in rebuilt.index.levels]


@pytest.mark.parametrize('writer', WRITERS)
def test_loaded_fried_eggs_equal_fresh_results(writer):
    """The saved analyses equal those computed now, from the saved egg"""
    egg = quail.load(os.path.join(PORTABLE, writer + '_timed.egg'))
    for name in ('accuracy', 'spc', 'lagcrp', 'irt'):
        loaded = quail.load(os.path.join(PORTABLE, writer + '_' + name + '.fegg'))
        fresh = egg.analyze(name)
        pd.testing.assert_frame_equal(loaded.data, fresh.data,
                                      check_exact=False, rtol=1e-12)
        assert (loaded.list_length, loaded.n_lists, loaded.n_subjects) == \
            (fresh.list_length, fresh.n_lists, fresh.n_subjects)
    loaded = quail.load(os.path.join(PORTABLE, writer + '_fingerprint.fegg'))
    fresh = egg.analyze('fingerprint', listgroup=['first', 'second'],
                        features=['category', 'length', 'temporal'])
    pd.testing.assert_frame_equal(loaded.data, fresh.data,
                                  check_exact=False, rtol=1e-12)


@pytest.mark.parametrize('writer', WRITERS)
def test_loaded_fried_egg_plots(writer):
    import matplotlib.pyplot as plt
    ax = quail.load(os.path.join(PORTABLE, writer + '_spc.fegg')).plot(show=False)
    assert len(ax.lines) > 0
    plt.close('all')


@pytest.mark.parametrize('writer', WRITERS)
def test_egg_of_either_pandas_loads(writer):
    truth = truth_of(writer)['timed.egg']
    path = os.path.join(PORTABLE, writer + '_timed.egg')
    for loaded in (quail.load(path), quail.load_egg(path),
                   quail.load_egg(path, update=False)):
        assert whole_egg(loaded) == truth
    assert whole_egg(make_egg()) == truth


def test_both_writers_saved_the_same_contents():
    two, three = truth_of('pandas2'), truth_of('pandas3')
    assert two['written_by'] != three['written_by']
    for name in ['timed.egg'] + [n + '.fegg' for n in FEGGS]:
        a, b = dict(two[name]), dict(three[name])
        if name not in ('timed.egg', 'mixed.fegg'):
            # the time at which each script ran
            assert a.pop('date_created') and b.pop('date_created')
        assert a == b, name


# -- older files -----------------------------------------------------------------

DEV = os.path.join(HERE, 'data', 'dev030')


def test_file_with_a_pickled_table_still_loads():
    """Version 1 of the format (development versions of quail 0.3.0): the
    DataFrame itself, here pickled by pandas 2.2.2, which every supported
    pandas reads."""
    path = os.path.join(DEV, 'fingerprint.fegg')
    saved = joblib.load(path)
    assert isinstance(saved['data'], pd.DataFrame)
    assert 'format_version' not in saved
    loaded = quail.load(path)
    assert loaded.analysis == 'fingerprint'
    assert np.array_equal(loaded.data.values, saved['data'].values, equal_nan=True)
    assert loaded.data.index.tolist() == saved['data'].index.tolist()


def test_whole_pickled_fried_egg_still_loads(tmp_path):
    fegg = make_egg().analyze('spc')
    path = str(tmp_path / 'whole.fegg')
    joblib.dump(fegg, path)
    assert_same_frame(quail.load(path).data, fegg.data)


def test_table_pickled_by_pandas_3():
    """A version 1 file whose DataFrame was pickled by pandas 3 (written by
    commit 8520ee4): pandas 3 reads it, pandas 2 cannot, and quail then says
    what the file is and how to convert it."""
    path = os.path.join(PORTABLE, 'pandas3_pickled_frame.fegg')
    if PANDAS_MAJOR >= 3:
        loaded = quail.load(path)
        assert list(loaded.data.columns)[-1] == 'temporal'
        # the same results as the file of tests/data/dev030, which the same
        # code wrote with pandas 2.2.2
        other = quail.load(os.path.join(DEV, 'fingerprint.fegg'))
        assert_same_frame(loaded.data, other.data)
        return
    # pandas 2.3 fails with a NotImplementedError and pandas 2.2 with a
    # TypeError: both name the string type of pandas 3
    with pytest.raises((NotImplementedError, TypeError), match='StringDtype'):
        joblib.load(path)
    for loader in (quail.load, load_fegg):
        with pytest.raises(ValueError) as error:
            loader(path)
        message = str(error.value)
        assert path in message
        assert 'installed pandas (' + pd.__version__ + ')' in message
        assert 'written with pandas 3 or later' in message
        assert 'quail.load(path).save(path)' in message
        assert 'StringDtype' in message
        assert isinstance(error.value.__cause__, (NotImplementedError, TypeError))


def test_converting_a_pickled_table(tmp_path):
    """Loading a version 1 file and saving it writes version 2"""
    path = os.path.join(DEV, 'fingerprint.fegg')
    out = str(tmp_path / 'converted.fegg')
    loaded = quail.load(path)
    loaded.save(out)
    saved = joblib.load(out)
    assert saved['format_version'] == 2
    assert pandas_objects(saved) == []
    assert_same_frame(quail.load(out).data, loaded.data)


def test_file_of_a_later_format_is_refused(tmp_path):
    path = str(tmp_path / 'spc.fegg')
    make_egg().analyze('spc').save(path)
    saved = joblib.load(path)
    saved['format_version'] = FEGG_FORMAT_VERSION + 1
    later = str(tmp_path / 'later.fegg')
    joblib.dump(saved, later)
    with pytest.raises(ValueError, match='later version of quail'):
        quail.load(later)


def test_file_that_is_not_a_fried_egg_is_still_refused(tmp_path):
    path = str(tmp_path / 'text.fegg')
    with open(path, 'w') as f:
        f.write('not a fried egg')
    with pytest.raises(ValueError, match='is not a quail fried egg'):
        quail.load(path)
