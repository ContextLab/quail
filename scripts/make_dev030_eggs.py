"""
Writes the files in tests/data/dev030 (run with quail at commit 8520ee4)

Development versions of quail 0.3.0 named the serial position feature
'Temporal'; the released version names it 'temporal' and converts files that
use the old name when they are loaded.  The files written here are what the
old code saved, for tests/test_temporal_rename.py:

    words.egg          Egg.save of an egg made from words: items have 'Temporal'
    automatic.egg      Egg.save of two subjects of the 'automatic' example data
    naturalistic.egg   Egg.save of two subjects of the 'naturalistic' example
                       data: items have 'temporal' (from the file of quail
                       0.2.x) and 'Temporal' (added by the development code)
    whole.egg          the words egg pickled whole with joblib.dump
    fingerprint.fegg   FriedEgg.save of the fingerprint of automatic.egg
    truth.json         results the old code computed from these eggs

whole.egg and fingerprint.fegg hold pickled DataFrames, as the old code wrote
them.  pandas reads the pickles of earlier versions but not always those of
later ones (pandas 2 cannot read the text labels of a DataFrame pickled by
pandas 3), so this script must be run with the oldest pandas that quail
supports with numpy 2 (pandas 2.2.2, numpy 2.0): the files then load with
every supported version.  It refuses to run with pandas 3 or later.

usage, in an environment with pandas==2.2.2 and numpy==2.0.*:
    pip install -e <checkout of 8520ee4>
    python scripts/make_dev030_eggs.py
"""
import json
import os
import warnings

import joblib
import pandas as pd
import quail

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'tests', 'data', 'dev030')


def table(fegg):
    data = fegg.data
    return {'columns': [str(c) for c in data.columns],
            'values': data.values.astype(float).tolist()}


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    assert 'Temporal' in quail.Egg(pres=[[['a']]], rec=[[['a']]]).feature_names, \
        'this script must be run with the development code (commit 8520ee4)'
    assert int(pd.__version__.split('.')[0]) < 3, \
        'run this script with pandas 2.2.2: files written with pandas %s ' \
        'could not be read with pandas 2' % pd.__version__
    os.makedirs(OUT, exist_ok=True)
    truth = {}

    words = quail.Egg(pres=[[['cat', 'bat', 'hat', 'rat'], ['zoo', 'animal', 'zebra', 'lion']]],
                      rec=[[['bat', 'cat', 'goat', 'hat'], ['animal', 'zoo', 'zebra']]])
    words.save(os.path.join(OUT, 'words.egg'))
    joblib.dump(words, os.path.join(OUT, 'whole.egg'), compress='zlib')
    truth['words'] = {'temporal': table(words.analyze('temporal')),
                      'spc': table(words.analyze('spc'))}

    automatic = quail.load_example_data('automatic').crack(subjects=[0, 1])
    automatic.save(os.path.join(OUT, 'automatic.egg'))
    fingerprint = automatic.analyze('fingerprint')
    fingerprint.save(os.path.join(OUT, 'fingerprint.fegg'))
    truth['automatic'] = {'feature_names': list(automatic.feature_names),
                          'fingerprint': table(fingerprint),
                          'temporal': table(automatic.analyze('temporal')),
                          'lagcrp': table(automatic.analyze('lagcrp'))}

    naturalistic = quail.load_example_data('naturalistic').crack(subjects=[0, 1])
    naturalistic.save(os.path.join(OUT, 'naturalistic.egg'))
    truth['naturalistic'] = {
        'feature_names': list(naturalistic.feature_names),
        'fingerprint': table(naturalistic.analyze('fingerprint')),
        'fingerprint_best': table(naturalistic.analyze('fingerprint', match='best')),
        'temporal_best': table(naturalistic.analyze('temporal', match='best')),
        'accuracy_best_topics': table(naturalistic.analyze(
            'accuracy', match='best', features=['topics']))}

    with open(os.path.join(OUT, 'truth.json'), 'w') as f:
        json.dump(truth, f, indent=1)
