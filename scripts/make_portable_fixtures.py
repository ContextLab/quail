"""
Writes the files in tests/data/portable (for tests/test_fix_portable_fegg.py)

Eggs and fried eggs saved by quail must load with every version of pandas
that quail supports, whichever version wrote them.  This script saves a small
egg and several fried eggs with the pandas of the environment that runs it,
under names that start with 'pandas<major version>_', next to a JSON file of
what each file holds (pandas<major version>_truth.json).  Run it once with
pandas 2 and once with pandas 3: the tests then load both sets of files with
whichever pandas runs them and compare them with the JSON files.

    pandas<N>_timed.egg         Egg.save of an egg with features and with
                                presentation and recall times
    pandas<N>_accuracy.fegg     FriedEgg.save of analyses of that egg ...
    pandas<N>_spc.fegg
    pandas<N>_lagcrp.fegg
    pandas<N>_fingerprint.fegg  ... with a list group named by words
    pandas<N>_irt.fegg          ... inter-response times
    pandas<N>_custom.fegg       ... of a custom analysis function
    pandas<N>_mixed.fegg        a table with text, integer, boolean and
                                object columns and text row labels
    pandas<N>_truth.json        the contents of the files above and the
                                versions that wrote them

One more file in that folder is not written by this script:
pandas3_pickled_frame.fegg is a fried egg as development versions of quail
0.3.0 saved it (a pickled DataFrame), written with pandas 3 by commit 8520ee4
(scripts/make_dev030_eggs.py).  pandas 2 cannot read it.

usage: python scripts/make_portable_fixtures.py
"""
import json
import math
import os
import platform
import warnings

import numpy as np
import pandas as pd

import quail

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'tests', 'data', 'portable')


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
    """The labels of an index (lists for a MultiIndex) and their Python types"""
    values = index.tolist()
    kinds = sorted({type(v).__name__ for label in values
                    for v in (label if isinstance(label, tuple) else (label,))})
    return {'names': plain(list(index.names)), 'labels': plain(values),
            'types': kinds}


def kind(dtype):
    """The kind of a column: 'text' whatever dtype the pandas at hand gives text"""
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


def make_egg():
    """Two subjects, two lists of four words with two features and times"""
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


def make_fried(egg):
    fried_eggs = {
        'accuracy': egg.analyze('accuracy'),
        'spc': egg.analyze('spc'),
        'lagcrp': egg.analyze('lagcrp'),
        'fingerprint': egg.analyze('fingerprint', listgroup=['first', 'second'],
                                   features=['category', 'length', 'temporal']),
        'irt': egg.analyze('irt'),
        'custom': egg.analyze(n_recalled),
    }
    mixed = pd.DataFrame(
        {'word': ['cat', 'dog', None], 3: [1, 2, 3], 'seen': [True, False, True],
         'rate': [0.25, float('nan'), 2.0], 'notes': [[1, 2], {'k': 'v'}, 'text']},
        index=pd.MultiIndex.from_tuples([('young', 0), ('young', 1), ('old', 0)],
                                        names=['Group', 'Run']))
    fried_eggs['mixed'] = quail.FriedEgg(
        data=mixed, analysis='mixed', list_length=3, n_lists=2, n_subjects=2,
        position=1, date_created='Tue Dec  8 20:00:00 2026',
        meta={'note': 'a table of several dtypes', 'levels': [1, 2]})
    return fried_eggs


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    os.makedirs(OUT, exist_ok=True)
    prefix = 'pandas' + pd.__version__.split('.')[0] + '_'
    egg = make_egg()
    egg.save(os.path.join(OUT, prefix + 'timed.egg'))
    truth = {'written_by': {'pandas': pd.__version__, 'numpy': np.__version__,
                            'python': platform.python_version()},
             'timed.egg': whole_egg(egg)}
    for name, fegg in make_fried(egg).items():
        fegg.save(os.path.join(OUT, prefix + name + '.fegg'))
        truth[name + '.fegg'] = fried(fegg)
    with open(os.path.join(OUT, prefix + 'truth.json'), 'w') as f:
        json.dump(truth, f, indent=1, allow_nan=False)
    print('wrote', OUT, 'files', prefix + '*')
