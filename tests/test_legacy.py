"""
Tests of quail.legacy, the reader of eggs saved by quail 0.2.x

The files in tests/data/legacy are real: they were written by quail 0.2.2
(deepdish 0.3.7, PyTables 3.9.2) with scripts/make_legacy_eggs.py. truth.pkl
holds the plain Python contents each one was saved from. The files whose names
end with .gz hold values that deepdish pickled, each of which takes 1 MB of
(mostly empty) space: they are unzipped before they are read.

Reading the files needs h5py, and hdf5plugin for those compressed with blosc:
the tests that need them are skipped where they are not installed.
"""
import gzip
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import quail
from quail import legacy
from quail.helpers import df2list

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'legacy')

# written by scripts/make_legacy_eggs.py, together with the eggs
with open(os.path.join(DATA, 'truth.pkl'), 'rb') as _f:
    TRUTH = pickle.load(_f)

EGG_FIELDS = ['pres', 'rec', 'dist_funcs', 'subjgroup', 'subjname', 'listgroup',
              'listname', 'date_created', 'meta']

# eggs holding arrays that deepdish compressed with blosc (its default in
# quail 0.2.x), which h5py only decodes with hdf5plugin
BLOSC = ['arrays.egg', 'edge.egg']
# eggs that hold no compressed data, or data compressed with zlib
PLAIN = ['words.egg', 'features.egg', 'arrays_zlib.egg', 'arrays_nocomp.egg']
ZIPPED = ['pickles.egg']
FEGGS = ['spc.fegg', 'fingerprint.fegg', 'lagcrp.fegg', 'accuracy_grouped.fegg']


@pytest.fixture
def h5py():
    return pytest.importorskip('h5py')


@pytest.fixture
def legacy_file(request, tmp_path):
    """The path of a legacy file, unzipped if need be; skips without h5py"""
    def get(name):
        pytest.importorskip('h5py')
        if name in BLOSC:
            pytest.importorskip('hdf5plugin')
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            return path
        unzipped = str(tmp_path / name)
        with gzip.open(path + '.gz', 'rb') as src, open(unzipped, 'wb') as dst:
            shutil.copyfileobj(src, dst)
        return unzipped
    return get


def is_number(x):
    return isinstance(x, (bool, int, float, complex, np.number, np.bool_))


def assert_same(a, b, where='saved'):
    """
    Exact equality of nested lists, tuples, dictionaries and arrays: the
    same types (a Python number and a numpy number of the same value are
    equal: deepdish itself gives back numpy numbers), the same keys, the same
    values, and for arrays the same dtype and shape. NaN equals NaN.
    """
    if is_number(a) and is_number(b):
        assert isinstance(a, (bool, np.bool_)) == isinstance(b, (bool, np.bool_)), where
        assert a == b or (a != a and b != b), where
        return
    assert type(a) is type(b), where
    if isinstance(a, dict):
        assert set(a) == set(b), where
        for key in a:
            assert_same(a[key], b[key], where + '[' + repr(key) + ']')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, where + '[' + str(i) + ']')
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, where
        assert a.shape == b.shape, where
        if a.dtype == object:
            assert_same(a.tolist(), b.tolist(), where)
        else:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'), where
    else:
        assert a == b, where


def separate(obj):
    """Copies nested lists, tuples and dictionaries so that no two places hold
    the same object (in the truth, as in the eggs they were saved from, a
    recalled item is the very dictionary of the presented item)"""
    if isinstance(obj, dict):
        return {key: separate(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(separate(value) for value in obj)
    if isinstance(obj, np.ndarray):
        return obj.copy()
    return obj


def truth_of(name):
    saved = separate(TRUTH[name])
    saved.pop('key_order', None)
    return saved


def egg_contents(egg):
    return {'pres': df2list(egg.pres), 'rec': df2list(egg.rec),
            'dist_funcs': egg.dist_funcs, 'subjgroup': egg.subjgroup,
            'subjname': egg.subjname, 'listgroup': egg.listgroup,
            'listname': egg.listname, 'date_created': egg.date_created,
            'meta': egg.meta}


def dense(meta):
    """Replaces the sparse matrices of edge.egg as the truth describes them"""
    meta = dict(meta)
    for key in ('sparse_csr', 'sparse_coo'):
        meta[key] = {'format': meta[key].format, 'dense': meta[key].toarray()}
    return meta


def read_checked(path, name):
    """What read_legacy_file returns, with the two values of edge.egg that
    cannot equal the truth as they are put in the form the truth has"""
    saved = legacy.read_legacy_file(path)
    if name == 'edge.egg':
        # deepdish stores an array without dimensions as a number
        assert saved['meta']['scalar_array'] == 4.5
        assert TRUTH[name]['meta']['scalar_array'].shape == ()
        saved['meta'] = dense(saved['meta'])
        saved['meta']['scalar_array'] = np.array(4.5)
    return saved


# -- is_legacy_egg -----------------------------------------------------------

@pytest.mark.parametrize('name', PLAIN + BLOSC + FEGGS + ['python2.egg'])
def test_is_legacy_egg_true_for_legacy_files(name):
    assert legacy.is_legacy_egg(os.path.join(DATA, name)) is True


def test_is_legacy_egg_false_for_new_egg(tmp_path):
    egg = quail.Egg(pres=[[['cat', 'bat', 'hat']]], rec=[[['bat', 'cat']]])
    path = str(tmp_path / 'new.egg')
    egg.save(path)
    assert os.path.isfile(path)
    assert legacy.is_legacy_egg(path) is False
    assert legacy.is_legacy_egg(tmp_path / 'new.egg') is False


def test_is_legacy_egg_false_for_other_files(tmp_path):
    text = tmp_path / 'notes.egg'
    text.write_text('this is not an egg\n')
    empty = tmp_path / 'empty.egg'
    empty.write_bytes(b'')
    assert legacy.is_legacy_egg(str(text)) is False
    assert legacy.is_legacy_egg(str(empty)) is False
    assert legacy.is_legacy_egg(str(tmp_path / 'missing.egg')) is False
    assert legacy.is_legacy_egg(str(tmp_path)) is False
    # a gzipped legacy egg is not an HDF5 file
    assert legacy.is_legacy_egg(os.path.join(DATA, 'pickles.egg.gz')) is False


def test_importing_quail_does_not_import_h5py():
    code = ("import sys, quail, quail.legacy; "
            "quail.legacy.is_legacy_egg(sys.argv[1]); "
            "print(sorted(m for m in ('h5py', 'hdf5plugin') if m in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code, os.path.join(DATA, 'words.egg')],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == '[]'


# -- the fixtures are what they are said to be -------------------------------

def test_fixture_compression(h5py):
    def filters(name):
        with h5py.File(os.path.join(DATA, name), 'r') as f:
            dataset = f['/pres/i0/i0/i0/topics']
            assert dataset.shape == (320,)
            plist = dataset.id.get_create_plist()
            return [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]

    blosc, shuffle, deflate = 32001, h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE
    assert filters('arrays.egg') == [blosc]
    assert filters('arrays_zlib.egg') == [shuffle, deflate]
    assert filters('arrays_nocomp.egg') == []


def test_fixture_soft_links(h5py):
    with h5py.File(os.path.join(DATA, 'features.egg'), 'r') as f:
        link = f.get('/rec/i0/i0/i0', getlink=True)
        assert isinstance(link, h5py.SoftLink)
        assert link.path == '/pres/i0/i0/i2'
    with h5py.File(os.path.join(DATA, 'words.egg'), 'r') as f:
        # None is stored once: the second None links to the first
        assert f.get('/listgroup', getlink=True).path == '/subjgroup'


# -- read_legacy_file: the saved contents, exactly ---------------------------

@pytest.mark.parametrize('name', PLAIN + BLOSC + ZIPPED)
def test_read_legacy_file_matches_truth(name, legacy_file):
    saved = read_checked(legacy_file(name), name)
    assert sorted(saved) == sorted(EGG_FIELDS)
    assert_same(saved, truth_of(name))


@pytest.mark.parametrize('name', PLAIN + BLOSC + ZIPPED)
def test_read_legacy_file_key_order_is_that_of_deepdish(name, legacy_file):
    saved = legacy.read_legacy_file(legacy_file(name))
    order = TRUTH[name]['key_order']
    assert list(saved) == order['root']
    assert list(saved['dist_funcs']) == order['dist_funcs']
    assert list(saved['pres'][0][0][0]) == order['item']
    assert list(saved['meta']) == order['meta']


def test_read_legacy_file_returns_python_values(legacy_file):
    saved = legacy.read_legacy_file(legacy_file('edge.egg'))
    meta = saved['meta']
    assert type(meta['int']) is int and type(meta['np_int32']) is int
    assert type(meta['float']) is float and type(meta['np_float32']) is float
    assert meta['true'] is True and meta['false'] is False and meta['np_bool'] is True
    assert type(meta['np_complex']) is complex
    assert type(meta['unicode']) is str and type(meta['empty']) is str
    assert type(meta['bytes']) is bytes and type(meta['bytes_dot']) is bytes
    assert meta['bigint'] == 2 ** 70 and type(meta['bigint']) is int
    assert meta['none'] is None
    assert type(saved['pres'][0][0][2]['item']) is int
    assert saved['pres'][0][0][0]['living'] is False
    assert meta['bools'].dtype == bool
    assert meta['ustr'].dtype == np.dtype('U2') and meta['bstr'].dtype == np.dtype('S3')
    assert meta['zeros'].shape == (0, 3) and meta['zeros'].dtype == np.float32


def test_read_legacy_file_does_not_share_objects(legacy_file):
    # in the file, a recalled item is a link to the presented item, and the
    # 'shared' meta entry a link to the 'nested' one
    saved = legacy.read_legacy_file(legacy_file('features.egg'))
    assert saved['rec'][0][0][0] == saved['pres'][0][0][2]
    assert saved['rec'][0][0][0] is not saved['pres'][0][0][2]
    assert saved['rec'][0][0][0]['loc'] is not saved['pres'][0][0][2]['loc']
    saved = legacy.read_legacy_file(legacy_file('edge.egg'))
    assert saved['meta']['shared'] == saved['meta']['nested']
    assert saved['meta']['shared'] is not saved['meta']['nested']
    saved['meta']['shared']['a']['b'].append('changed')
    assert saved['meta']['nested']['a']['b'] == [1, 'two', 3.0, None, [4, 5]]


def test_python2_style_egg_is_read_as_saved(legacy_file):
    # as in the example eggs shipped with quail 0.2.2: strings are bytes,
    # there is no meta data, and missing recalls are {'item': None}
    saved = legacy.read_legacy_file(legacy_file('python2.egg'))
    assert_same(saved, TRUTH['python2.egg'])
    assert saved['pres'][0][0][0]['item'] == b'CAT'
    assert 'meta' not in saved


# -- load_legacy_egg ---------------------------------------------------------

@pytest.mark.parametrize('name', PLAIN + BLOSC + ZIPPED)
def test_load_legacy_egg_equals_egg_built_from_truth(name, legacy_file):
    egg = legacy.load_legacy_egg(legacy_file(name))
    assert isinstance(egg, quail.Egg)
    truth = truth_of(name)
    direct = quail.Egg(**truth)

    loaded, expected = egg_contents(egg), egg_contents(direct)
    if name == 'edge.egg':
        assert loaded['meta']['scalar_array'] == 4.5
        loaded['meta'] = dict(dense(loaded['meta']), scalar_array=np.array(4.5))
        # bytes are decoded: under Python 2, the strings of an egg were bytes
        assert loaded['meta']['bytes'] == 'raw' and loaded['meta']['bytes_dot'] == 'raw bytes.'
        loaded['meta'].update(bytes=b'raw', bytes_dot=b'raw bytes.')
    assert_same(loaded, expected)
    assert list(egg.pres.index) == list(direct.pres.index)
    assert list(egg.rec.columns) == list(direct.rec.columns)
    assert (egg.n_subjects, egg.n_lists, egg.list_length) == \
        (direct.n_subjects, direct.n_lists, direct.list_length)

    # and the fields that Egg takes as they are equal what was saved
    for field in ['subjgroup', 'subjname', 'listgroup', 'listname', 'date_created']:
        assert_same(getattr(egg, field), truth[field], field)
    for feature, dist_func in truth['dist_funcs'].items():
        assert egg.dist_funcs[feature] == dist_func


@pytest.mark.parametrize('name', PLAIN + BLOSC)
def test_load_legacy_egg_items_and_features(name, legacy_file):
    egg = legacy.load_legacy_egg(legacy_file(name))
    truth = truth_of(name)
    for field in ('pres', 'rec'):
        loaded = df2list(getattr(egg, field))
        assert len(loaded) == len(truth[field])
        for sub, tsub in zip(loaded, truth[field]):
            assert len(sub) == len(tsub)
            for lst, tlst in zip(sub, tsub):
                assert len(lst) == len(tlst)
                for item, titem in zip(lst, tlst):
                    # every saved key (the item and its features) is there
                    # with its saved value
                    for key, value in titem.items():
                        assert_same(item[key], value, field + ' ' + key)


def test_load_legacy_egg_values(legacy_file):
    egg = legacy.load_legacy_egg(legacy_file('features.egg'))
    assert egg.get_pres_items().values.tolist() == [
        ['cat', 'bus', 'dog'], ['car', 'owl', 'van'],
        ['pig', 'jet', 'cow'], ['fox', 'cab', 'bee']]
    rec = egg.get_rec_items().values.tolist()
    assert rec[0][:2] == ['dog', 'cat'] and pd.isnull(rec[0][2])
    assert rec[1] == ['owl', 'car', 'van']
    assert rec[2][0] == 'jet' and pd.isnull(rec[2][1]) and pd.isnull(rec[2][2])
    first = egg.pres.iloc[0, 0]
    assert first['category'] == 'animal' and first['size'] == 1.5 and first['loc'] == [0, 1]
    assert egg.meta == {'experiment': 'demo', 'n': 2}
    assert egg.subjgroup == ['a', 'b'] and egg.subjname == 'Group'
    assert egg.listgroup == ['early', 'late'] and egg.listname == 'Phase'
    assert egg.date_created == TRUTH['features.egg']['date_created']
    assert egg.dist_funcs['category'] == 'match'
    assert egg.dist_funcs['size'] == 'euclidean' and egg.dist_funcs['loc'] == 'euclidean'


def test_load_legacy_egg_edge_cases(legacy_file):
    egg = legacy.load_legacy_egg(legacy_file('edge.egg'))
    items = egg.get_pres_items().values.tolist()
    assert items[0] == ['caf\xe9', '猫', 7]
    assert items[1] == ['na\xefve', 'end.', 'x']
    assert items[2] == ['a', 'b', 'c']
    # the second subject saw one list: the other is padded
    assert all(pd.isnull(x) for x in items[3])
    rec = egg.get_rec_items().values.tolist()
    assert rec[0] == ['猫', 7, 'caf\xe9']
    assert all(pd.isnull(x) for x in rec[1])  # a list without recalls
    assert rec[2][0] == 'c'
    assert egg.pres.iloc[0, 1]['living'] is True
    assert egg.subjgroup == [1, 2] and egg.subjname == 'Age'
    assert egg.listgroup == [['x', 'y'], ['z', 'z']] and egg.listname == 'Cond'
    assert egg.dist_funcs['len'] == 'lambda a, b: abs(a - b)'
    assert egg.dist_funcs['living'] == 'euclidean'
    assert egg.meta['unicode'] == 'd\xe9j\xe0 vu 猫'
    assert egg.meta['tuple'] == (1, 'x', (2.5, None))
    assert np.array_equal(egg.meta['big'], np.arange(1000.).reshape(10, 100) % 7)


def test_load_legacy_egg_array_features(legacy_file):
    rng = np.random.RandomState(0)
    pres = [rng.rand(320) for i in range(3)]
    rec = [rng.rand(320) for i in range(1)]
    for name in ['arrays.egg', 'arrays_zlib.egg', 'arrays_nocomp.egg']:
        egg = legacy.load_legacy_egg(legacy_file(name))
        for i in range(3):
            cell = egg.pres.iloc[0, i]
            assert cell['item'] == i
            assert cell['topics'].dtype == np.float64
            assert np.array_equal(cell['topics'], pres[i])
        assert np.array_equal(egg.rec.iloc[0, 0]['topics'], rec[0])
        assert egg.dist_funcs['topics'] == 'euclidean'


def test_load_legacy_egg_decodes_python2_strings(legacy_file):
    egg = legacy.load_legacy_egg(legacy_file('python2.egg'))
    assert egg.get_pres_items().values.tolist() == [['CAT', 'HORSE', 'MOUSE']]
    assert egg.get_rec_items().values.tolist() == [['MOUSE', 'CAT', None]]
    assert egg.pres.iloc[0, 1]['size'] == 'large' and egg.pres.iloc[0, 1]['wordLength'] == 5
    assert egg.dist_funcs['size'] == 'match' and egg.dist_funcs['wordLength'] == 'euclidean'
    assert egg.subjname == 'Subject' and egg.listname == 'List'
    assert egg.date_created == 'Mon Feb 12 14:37:10 2018'
    assert egg.subjgroup is None and egg.listgroup is None
    assert egg.meta == {}

    direct = quail.Egg(
        pres=[[[{'item': 'CAT', 'size': 'small', 'wordLength': 3},
                {'item': 'HORSE', 'size': 'large', 'wordLength': 5},
                {'item': 'MOUSE', 'size': 'small', 'wordLength': 5}]]],
        rec=[[[{'item': 'MOUSE', 'size': 'small', 'wordLength': 5},
               {'item': 'CAT', 'size': 'small', 'wordLength': 3}]]])
    for analysis in ['accuracy', 'spc', 'fingerprint']:
        loaded = egg.analyze(analysis).data
        expected = direct.analyze(analysis).data
        pd.testing.assert_frame_equal(loaded, expected)
    assert egg.analyze('accuracy').data.values.tolist() == [[2 / 3]]


def test_loaded_egg_can_be_cracked_and_saved(legacy_file, tmp_path):
    # what quail.load_egg does next: rebuild the egg, keeping its meta data
    egg = legacy.load_legacy_egg(legacy_file('features.egg'))
    cracked = egg.crack()
    assert_same(df2list(cracked.pres), df2list(egg.pres))
    assert_same(df2list(cracked.rec), df2list(egg.rec))
    cracked.save(str(tmp_path / 'converted.egg'))
    assert legacy.is_legacy_egg(str(tmp_path / 'converted.egg')) is False
    again = quail.load_egg(str(tmp_path / 'converted.egg'))
    assert_same(df2list(again.pres), df2list(egg.pres))
    assert_same(df2list(again.rec), df2list(egg.rec))
    assert again.meta == {'experiment': 'demo', 'n': 2}


# -- analyses of a loaded egg ------------------------------------------------

ANALYSES = ['accuracy', 'spc', 'pfr', 'pnr', 'lagcrp', 'temporal', 'fingerprint']


# edge.egg names a distance function by its lambda source, which a fingerprint
# cannot be computed with (no version of quail evaluates such a string)
@pytest.mark.parametrize('name,analysis', [
    (name, analysis) for name in ['features.egg', 'words.egg', 'edge.egg']
    for analysis in ANALYSES if (name, analysis) != ('edge.egg', 'fingerprint')])
def test_analyses_equal_those_of_egg_built_from_truth(name, analysis, legacy_file):
    egg = legacy.load_legacy_egg(legacy_file(name))
    truth = truth_of(name)
    # built from the lists the egg was saved from, never from the file
    direct = quail.Egg(**truth)
    kwargs = {'position': 1} if analysis == 'pnr' else {}
    loaded = egg.analyze(analysis, **kwargs)
    expected = direct.analyze(analysis, **kwargs)
    assert loaded.analysis == expected.analysis
    assert loaded.data.shape[0] > 0
    # the features of a loaded egg come in the order deepdish stored them in
    assert sorted(loaded.data.columns, key=str) == sorted(expected.data.columns, key=str)
    pd.testing.assert_frame_equal(loaded.data[list(expected.data.columns)], expected.data)


def test_analysis_values_of_loaded_egg(legacy_file):
    egg = legacy.load_legacy_egg(legacy_file('features.egg'))
    # worked out by hand from the lists in scripts/make_legacy_eggs.py:
    # recalls of 2/3, 3/3, 1/3 and 2/3 items
    accuracy = egg.analyze('accuracy').data.values.ravel()
    assert np.allclose(accuracy, [2 / 3, 1, 1 / 3, 2 / 3])
    spc = egg.analyze('spc').data.values
    assert spc.tolist() == [[1, 0, 1], [1, 1, 1], [0, 1, 0], [1, 0, 1]]
    # and the same as quail 0.2.2 computed from the same lists
    assert np.array_equal(spc, TRUTH['spc.fegg']['data_values'])


# -- pickled values ----------------------------------------------------------

def test_pickled_plain_data_is_read(legacy_file):
    saved = legacy.read_legacy_file(legacy_file('pickles.egg'))
    meta = saved['meta']
    assert meta['long_list'] == list(range(300))
    assert meta['int_keys'] == {1: 'one', 2: ['two', 2.0]}
    assert meta['objects'].dtype == object and meta['objects'].tolist() == ['a', 1, None]
    assert meta['complex'] == 1 + 2j
    assert meta['forced'] == [1, 'x']
    assert len(meta['long_mixed']) == 300
    assert np.array_equal(meta['long_mixed'][297], np.arange(3))


def test_pickled_class_instance_is_refused(legacy_file):
    path = legacy_file('pickled_class.egg')
    for load in (legacy.load_legacy_egg, legacy.read_legacy_file):
        with pytest.raises(ValueError) as error:
            load(path)
        message = str(error.value)
        assert "'/meta/when'" in message
        assert 'datetime.date' in message
        assert 'plain data' in message and 'could run code' in message
        assert 'quail 0.2.2' in message


def test_data_unpickler_refuses_callables():
    # what the reader decodes pickles with, given pickles made here: plain
    # data loads, anything that names another class or function does not
    plain = {'a': [1, 2.5, 'x', None, (True, b'y')], 2: {3, 4}, 'z': 1 + 2j,
             'arr': np.arange(4).reshape(2, 2), 'obj': np.array(['a', 1], dtype=object)}
    for protocol in range(0, pickle.HIGHEST_PROTOCOL + 1):
        assert_same(legacy._unpickle_data(pickle.dumps(plain, protocol)), plain)
    import datetime
    import pathlib
    for value in [os.system, print, datetime.date(2020, 1, 2), pathlib.PurePosixPath('a'),
                  quail.Egg, np.random.RandomState(0), [1, {'deep': eval}]]:
        for protocol in (0, 2, pickle.HIGHEST_PROTOCOL):
            with pytest.raises(legacy._ForbiddenPickle):
                legacy._unpickle_data(pickle.dumps(value, protocol))


# -- fried eggs --------------------------------------------------------------

@pytest.mark.parametrize('name', FEGGS)
def test_load_legacy_fegg_matches_truth(name, legacy_file):
    fegg = legacy.load_legacy_fegg(legacy_file(name))
    truth = TRUTH[name]
    assert isinstance(fegg, quail.FriedEgg)
    data = fegg.data
    assert isinstance(data, pd.DataFrame)
    assert data.values.dtype == np.float64
    assert np.array_equal(data.values, truth['data_values'], equal_nan=True)
    assert isinstance(data.index, pd.MultiIndex)
    assert list(data.index) == truth['data_index']
    assert list(data.index.names) == truth['data_index_names']
    assert list(data.columns) == truth['data_columns']
    assert data.columns.name == truth['data_columns_name']
    for field in ['analysis', 'list_length', 'n_lists', 'n_subjects', 'position',
                  'date_created', 'meta']:
        assert_same(getattr(fegg, field), truth[field], field)


def test_load_legacy_fegg_values(legacy_file):
    fegg = legacy.load_legacy_fegg(legacy_file('spc.fegg'))
    assert fegg.analysis == 'spc' and fegg.list_length == 3
    assert fegg.data.index.names == ['Subject', 'List']
    assert fegg.data.loc[(1, 0)].tolist() == [0.0, 1.0, 0.0]
    assert fegg.get_data().equals(fegg.data)

    fegg = legacy.load_legacy_fegg(legacy_file('accuracy_grouped.fegg'))
    assert fegg.data.index.names == ['Subject', 'List']
    assert list(fegg.data.index) == [(0, 'early'), (0, 'late'), (1, 'early'), (1, 'late')]
    assert np.allclose(fegg.data.values.ravel(), [2 / 3, 1, 1 / 3, 2 / 3])

    fegg = legacy.load_legacy_fegg(legacy_file('fingerprint.fegg'))
    assert list(fegg.data.columns) == ['category', 'size', 'loc', 'temporal']

    fegg = legacy.load_legacy_fegg(legacy_file('lagcrp.fegg'))
    assert list(fegg.data.columns) == [-3, -2, -1, 0, 1, 2, 3]
    assert np.isnan(fegg.data.values).any()


def test_load_legacy_fegg_unreadable_table(legacy_file):
    with pytest.raises(ValueError) as error:
        legacy.load_legacy_fegg(legacy_file('strings.fegg'))
    message = str(error.value)
    assert 'fried egg saved by quail 0.2.x' in message
    assert 'columns that are not numbers' in message
    assert 're-run the analysis' in message and 'analyze' in message


# -- files that are not what was asked for -----------------------------------

def test_egg_and_fried_egg_are_told_apart(legacy_file):
    with pytest.raises(ValueError, match='fried egg, not an egg.*load_legacy_fegg'):
        legacy.load_legacy_egg(legacy_file('spc.fegg'))
    with pytest.raises(ValueError, match='egg, not a fried egg.*load_legacy_egg'):
        legacy.load_legacy_fegg(legacy_file('words.egg'))


def test_files_that_are_not_legacy_eggs(tmp_path):
    with pytest.raises(FileNotFoundError):
        legacy.load_legacy_egg(str(tmp_path / 'missing.egg'))
    text = tmp_path / 'notes.egg'
    text.write_text('this is not an egg\n')
    new = str(tmp_path / 'new.egg')
    quail.Egg(pres=[[['cat', 'bat']]], rec=[[['bat']]]).save(new)
    for path in (str(text), new):
        for load in (legacy.load_legacy_egg, legacy.load_legacy_fegg):
            with pytest.raises(ValueError, match='not an HDF5 file'):
                load(path)


def test_hdf5_file_that_is_not_an_egg(h5py, tmp_path):
    path = str(tmp_path / 'other.egg')
    with h5py.File(path, 'w') as f:
        f.create_dataset('numbers', data=np.arange(5))
    assert legacy.is_legacy_egg(path) is True
    with pytest.raises(ValueError, match="not a quail 0.2.x egg .*'numbers'"):
        legacy.load_legacy_egg(path)
    with pytest.raises(ValueError, match="not a quail 0.2.x fried egg"):
        legacy.load_legacy_fegg(path)


def test_truncated_file(h5py, tmp_path):
    with open(os.path.join(DATA, 'words.egg'), 'rb') as f:
        head = f.read(2000)
    path = tmp_path / 'truncated.egg'
    path.write_bytes(head)
    with pytest.raises(ValueError, match='could not be read as an HDF5 file'):
        legacy.load_legacy_egg(str(path))


# -- missing optional dependencies -------------------------------------------
# These two run where the dependency really is missing (the job that tests
# quail without its extras), and are skipped where it is installed.

def test_error_without_h5py():
    if importlib.util.find_spec('h5py') is not None:
        pytest.skip('h5py is installed')
    for load, name in [(legacy.load_legacy_egg, 'words.egg'),
                       (legacy.load_legacy_fegg, 'spc.fegg')]:
        with pytest.raises(ImportError) as error:
            load(os.path.join(DATA, name))
        assert 'h5py' in str(error.value)
        assert 'pip install "quail[legacy]"' in str(error.value)


def test_error_without_hdf5plugin(h5py):
    if importlib.util.find_spec('hdf5plugin') is not None:
        pytest.skip('hdf5plugin is installed')
    if h5py.h5z.filter_avail(32001):
        pytest.skip('this build of HDF5 decodes blosc by itself')
    with pytest.raises(ImportError) as error:
        legacy.load_legacy_egg(os.path.join(DATA, 'arrays.egg'))
    assert 'blosc' in str(error.value) and 'hdf5plugin' in str(error.value)
    assert 'pip install "quail[legacy]"' in str(error.value)
    # eggs that are not compressed with blosc do not need hdf5plugin
    for name in PLAIN:
        assert isinstance(legacy.load_legacy_egg(os.path.join(DATA, name)), quail.Egg)
    assert 'hdf5plugin' not in sys.modules


def test_datasets_stored_outside_the_file_are_refused(tmp_path):
    """An HDF5 file can point at bytes in another file; the reader must not
    follow that (it would copy another local file's contents into the egg)."""
    h5py = pytest.importorskip('h5py')
    from quail.legacy import read_legacy_file

    secret = tmp_path / 'other.bin'
    secret.write_bytes(np.arange(4, dtype='<i8').tobytes())

    external = str(tmp_path / 'external.egg')
    with h5py.File(external, 'w') as f:
        f.create_dataset('pres', shape=(4,), dtype='<i8',
                         external=[(str(secret), 0, 32)])
    # h5py itself would happily read the other file's numbers
    with h5py.File(external, 'r') as f:
        assert list(f['pres'][()]) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match='outside this file'):
        read_legacy_file(external)

    source = str(tmp_path / 'source.h5')
    with h5py.File(source, 'w') as f:
        f.create_dataset('x', data=np.arange(4, dtype='<i8'))
    virtual = str(tmp_path / 'virtual.egg')
    layout = h5py.VirtualLayout(shape=(4,), dtype='<i8')
    layout[:] = h5py.VirtualSource(source, 'x', shape=(4,))
    with h5py.File(virtual, 'w') as f:
        f.create_virtual_dataset('pres', layout)
    with pytest.raises(ValueError, match='outside this file'):
        read_legacy_file(virtual)


@pytest.mark.parametrize('loader', ['load', 'load_egg'])
@pytest.mark.parametrize('name', ['words', 'features', 'arrays'])
def test_public_loaders_read_legacy_eggs(loader, name):
    """quail.load and quail.load_egg recognise a 0.2.x egg by its contents and
    give the same egg as the legacy reader, ready to analyse."""
    pytest.importorskip('h5py')
    if name == 'arrays':
        pytest.importorskip('hdf5plugin')  # blosc-compressed
    import quail
    from quail.legacy import load_legacy_egg
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'data', 'legacy', name + '.egg')
    direct = load_legacy_egg(path)
    egg = getattr(quail, loader)(path)
    assert isinstance(egg, quail.Egg)
    assert egg.get_pres_items().equals(direct.get_pres_items())
    assert egg.get_rec_items().equals(direct.get_rec_items())
    # the extension can be left out, as for new eggs
    again = getattr(quail, loader)(path[:-len('.egg')])
    assert again.get_pres_items().equals(direct.get_pres_items())
    # and the loaded egg can be analysed and saved in the new format
    assert np.allclose(egg.analyze('accuracy').data.values,
                       direct.analyze('accuracy').data.values, equal_nan=True)


def test_legacy_egg_resaved_in_the_new_format(tmp_path):
    pytest.importorskip('h5py')
    import quail
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'data', 'legacy', 'features.egg')
    old = quail.load_egg(path)
    old.save(str(tmp_path / 'converted'))
    new = quail.load_egg(str(tmp_path / 'converted.egg'))
    assert not quail.legacy.is_legacy_egg(str(tmp_path / 'converted.egg'))
    assert new.get_pres_items().equals(old.get_pres_items())
    assert new.get_rec_items().equals(old.get_rec_items())
    assert new.meta == old.meta


def test_public_loader_reads_legacy_fried_egg():
    pytest.importorskip('h5py')
    import quail
    from quail.legacy import load_legacy_fegg
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'data', 'legacy', 'spc.fegg')
    from quail.load import load_fegg
    fegg = load_fegg(path)
    direct = load_legacy_fegg(path)
    assert isinstance(fegg, quail.FriedEgg)
    assert fegg.analysis == direct.analysis == 'spc'
    assert np.allclose(fegg.data.values, direct.data.values, equal_nan=True)
