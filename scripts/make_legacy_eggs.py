"""Writes real quail 0.2.x eggs, for testing quail.legacy

Run with quail 0.2.2 (which saves with deepdish), from outside the repository:

    python -I make_legacy_eggs.py <outdir>

Writes legacy .egg and .fegg files plus truth.pkl, a pickle (protocol 2) of
the plain-Python contents each one was saved from, keyed by file name. For
eggs the truth also holds 'key_order': the order of the dictionary keys as
deepdish itself loads them back (it differs from the order they were saved
in). The files in tests/data/legacy were written by this script.
"""
import os, sys, gzip, pickle, warnings, datetime
warnings.simplefilter('ignore')
import numpy as np
import deepdish as dd
from scipy import sparse
import quail
from quail.helpers import df2list

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
truth = {}


def record(name, egg, **save_kw):
    name = name + '.egg'
    egg.save(os.path.join(out, name), **save_kw)
    loaded = dd.io.load(os.path.join(out, name))
    truth[name] = {
        'pres': df2list(egg.pres), 'rec': df2list(egg.rec),
        'dist_funcs': egg.dist_funcs, 'subjgroup': egg.subjgroup,
        'subjname': egg.subjname, 'listgroup': egg.listgroup,
        'listname': egg.listname, 'date_created': egg.date_created,
        'meta': egg.meta,
        'key_order': {'root': list(loaded), 'dist_funcs': list(loaded['dist_funcs']),
                      'item': list(loaded['pres'][0][0][0]), 'meta': list(loaded['meta'])},
    }


def record_fegg(name, fe):
    # FriedEgg.save needs a meta attribute, which analyze does not set
    fe.meta = {}
    fe.save(os.path.join(out, name))
    truth[name + '.fegg'] = {
        'data_values': fe.data.values, 'data_index': list(fe.data.index),
        'data_index_names': list(fe.data.index.names),
        'data_columns': list(fe.data.columns), 'data_columns_name': fe.data.columns.name,
        'analysis': fe.analysis, 'list_length': fe.list_length, 'n_lists': fe.n_lists,
        'n_subjects': fe.n_subjects, 'position': fe.position,
        'date_created': fe.date_created, 'meta': fe.meta}


# 1. words only, one subject, ragged recalls
record('words', quail.Egg(pres=[[['cat', 'bat', 'hat'], ['zoo', 'animal', 'zebra']]],
                          rec=[[['bat', 'cat'], ['animal', 'zoo', 'zebra']]]))

# 2. two subjects, string + numeric + list features, meta, groups
pres = [[[{'item': w, 'category': c, 'size': s, 'loc': [x, y]}
          for w, c, s, x, y in lst] for lst in sub] for sub in [
    [[('cat', 'animal', 1.5, 0, 1), ('bus', 'vehicle', 9.0, 2, 3), ('dog', 'animal', 2.0, 4, 5)],
     [('car', 'vehicle', 7.0, 1, 1), ('owl', 'animal', 0.5, 2, 2), ('van', 'vehicle', 8.0, 3, 3)]],
    [[('pig', 'animal', 3.0, 5, 0), ('jet', 'vehicle', 30.0, 6, 1), ('cow', 'animal', 6.0, 7, 2)],
     [('fox', 'animal', 1.0, 8, 3), ('cab', 'vehicle', 7.5, 9, 4), ('bee', 'animal', 0.1, 1, 5)]]]]
rec = [[[pres[0][0][2], pres[0][0][0]], [pres[0][1][1], pres[0][1][0], pres[0][1][2]]],
       [[pres[1][0][1]], [pres[1][1][2], pres[1][1][0]]]]
record('features', quail.Egg(pres=pres, rec=rec, meta={'experiment': 'demo', 'n': 2},
                             subjgroup=['a', 'b'], subjname='Group',
                             listgroup=['early', 'late'], listname='Phase'))

# 3. array-valued features (naturalistic style), saved with the default
#    compression (blosc), with zlib and with none. The arrays are long enough
#    (more than 300 values) for deepdish to compress them; an egg without
#    arrays holds nothing that is compressed, whatever was asked for
rng = np.random.RandomState(0)
npres = [[[{'item': i, 'topics': rng.rand(320)} for i in range(3)]]]
nrec = [[[{'item': i, 'topics': rng.rand(320)} for i in range(1)]]]
aegg = quail.Egg(pres=npres, rec=nrec)
record('arrays', aegg)
record('arrays_zlib', aegg, compression='zlib')
record('arrays_nocomp', aegg, compression=None)

# 4. fried eggs: integer columns (spc), string columns (fingerprint), NaNs
#    and negative columns (lagcrp), string index levels (grouped accuracy)
fe = quail.Egg(pres=pres, rec=rec).analyze('spc')
try:
    fe.save(os.path.join(out, 'spc_asis'))
    print('fegg save as returned by analyze: OK')
except Exception as err:
    print('fegg save as returned by analyze FAILED:', repr(err))
record_fegg('spc', fe)
record_fegg('fingerprint', quail.Egg(pres=pres, rec=rec).analyze('fingerprint'))
record_fegg('lagcrp', quail.Egg(pres=pres, rec=rec).analyze('lagcrp'))
record_fegg('accuracy_grouped', quail.Egg(pres=pres, rec=rec).analyze(
    'accuracy', listgroup=['early', 'late'], listname='Phase'))

# 5. edge cases: unicode and integer items, bool features, a list with no
#    recalls, a subject with fewer lists, nested listgroup, integer subjgroup,
#    a lambda distance function, and meta data of every kind deepdish stores
#    without pickling (the integer too big for HDF5 is the exception: PyTables
#    pickles it into an attribute)
epres = [[[{'item': u'caf\xe9', 'living': False, 'len': 4},
           {'item': u'猫', 'living': True, 'len': 1},
           {'item': 7, 'living': False, 'len': 1}],
          [{'item': u'na\xefve', 'living': False, 'len': 5},
           {'item': 'end.', 'living': True, 'len': 4},
           {'item': 'x', 'living': True, 'len': 1}]],
         [[{'item': 'a', 'living': True, 'len': 1},
           {'item': 'b', 'living': False, 'len': 1},
           {'item': 'c', 'living': True, 'len': 1}]]]
erec = [[[epres[0][0][1], epres[0][0][2], epres[0][0][0]], []],
        [[epres[1][0][2]]]]
emeta = {
    'none': None, 'empty': '', 'true': True, 'false': False, 'int': -3,
    'float': 2.5, 'nan': float('nan'), 'np_complex': np.complex128(1 + 2j), 'bytes': b'raw',
    'unicode': u'd\xe9j\xe0 vu 猫', 'dot': 'ends with a dot.',
    'bytes_dot': b'raw bytes.', 'bigint': 2 ** 70,
    'np_int32': np.int32(5), 'np_float32': np.float32(0.25), 'np_bool': np.bool_(True),
    'nested': {'a': {'b': [1, 'two', 3.0, None, [4, 5]]}, 'empty_dict': {}},
    'tuple': (1, 'x', (2.5, None)), 'empty_list': [], 'empty_tuple': (),
    'ints': np.arange(6, dtype=np.int16).reshape(2, 3),
    'bools': np.array([True, False, True]),
    'complexes': np.array([1 + 1j, 2 - 2j]),
    'ustr': np.array([u'ab', u'猫c', u'd']),
    'bstr': np.array([b'ab', b'cde']),
    'zeros': np.zeros((0, 3), dtype=np.float32),
    'scalar_array': np.array(4.5),
    'big': np.arange(1000, dtype=np.float64).reshape(10, 100) % 7,
    'sparse_csr': sparse.csr_matrix(np.array([[0, 1.5, 0], [2.5, 0, 0]])),
    'sparse_coo': sparse.coo_matrix(np.array([[0, 1, 0], [2, 0, 3]])),
}
emeta['shared'] = emeta['nested']
edge = quail.Egg(pres=epres, rec=erec, meta=emeta, subjgroup=[1, 2], subjname='Age',
                 listgroup=[['x', 'y'], ['z', 'z']], listname='Cond',
                 dist_funcs={'len': 'euclidean'})
# quail 0.2.2 replaced the distance functions given to Egg with its defaults,
# so a custom one can only be in a saved egg if it was set afterwards
edge.dist_funcs['len'] = 'lambda a, b: abs(a - b)'
record('edge', edge)
# sparse matrices do not pickle portably across scipy versions
tmeta = dict(truth['edge.egg']['meta'])
for k in ('sparse_csr', 'sparse_coo'):
    tmeta[k] = {'format': tmeta[k].format, 'dense': tmeta[k].toarray()}
truth['edge.egg']['meta'] = tmeta

# 6. meta data that deepdish pickles: lists of 256 items or more,
#    dictionaries whose keys are not all strings, object arrays (plain data,
#    in pickles.egg) and instances of classes (in pickled_class.egg). Each
#    pickle takes 1 MB of mostly empty space in the file, so these two are
#    gzipped
def record_gz(name, egg):
    record(name, egg)
    path = os.path.join(out, name + '.egg')
    with open(path, 'rb') as f:
        raw = f.read()
    with open(path + '.gz', 'wb') as f:
        with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
            g.write(raw)
    os.remove(path)


record_gz('pickles', quail.Egg(pres=[[['a', 'b']]], rec=[[['b']]], meta={
    'long_list': list(range(300)),
    'int_keys': {1: 'one', 2: ['two', 2.0]},
    'objects': np.array(['a', 1, None], dtype=object),
    'long_mixed': [np.arange(3), 'a', None] * 100, 'complex': 1 + 2j,
    'forced': dd.io.ForcePickle([1, 'x'])}))
# deepdish gives back what ForcePickle wraps
truth['pickles.egg']['meta'] = dict(truth['pickles.egg']['meta'], forced=[1, 'x'])
record_gz('pickled_class', quail.Egg(pres=[[['a', 'b']]], rec=[[['b']]],
                                     meta={'when': datetime.date(2020, 1, 2)}))

# 7. an egg laid out like those written under Python 2 (such as the example
#    eggs shipped with quail 0.2.2, saved in February 2018): every string is
#    bytes, there is no meta data, and recalls are padded with None items
p2pres = [[[{'item': b'CAT', 'size': b'small', 'wordLength': 3},
            {'item': b'HORSE', 'size': b'large', 'wordLength': 5},
            {'item': b'MOUSE', 'size': b'small', 'wordLength': 5}]]]
p2 = {'pres': p2pres, 'rec': [[[p2pres[0][0][2], p2pres[0][0][0], {'item': None}]]],
      'dist_funcs': {'size': b'match', 'wordLength': b'euclidean'},
      'subjgroup': None, 'subjname': b'Subject', 'listgroup': None,
      'listname': b'List', 'date_created': b'Mon Feb 12 14:37:10 2018'}
dd.io.save(os.path.join(out, 'python2.egg'), p2, compression='blosc')
truth['python2.egg'] = p2

# 8. a fried egg whose table quail.legacy does not read (a column of strings,
#    which pandas pickles: gzipped for the same reason as above)
import pandas as pd
dd.io.save(os.path.join(out, 'strings.fegg'), {
    'data': pd.DataFrame({'word': ['a', 'b'], 'score': [0.5, 1.0]}),
    'analysis': 'accuracy', 'list_length': 3, 'n_lists': 2, 'n_subjects': 2,
    'position': 0, 'date_created': 'Tue Dec  8 16:02:32 2026', 'meta': {}},
    compression='blosc')
with open(os.path.join(out, 'strings.fegg'), 'rb') as f:
    raw = f.read()
with open(os.path.join(out, 'strings.fegg.gz'), 'wb') as f:
    with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as g:
        g.write(raw)
os.remove(os.path.join(out, 'strings.fegg'))

with open(os.path.join(out, 'truth.pkl'), 'wb') as f:
    pickle.dump(truth, f, protocol=2)
total = 0
for n in sorted(os.listdir(out)):
    total += os.path.getsize(os.path.join(out, n))
    print(n, os.path.getsize(os.path.join(out, n)))
print('total', total)
