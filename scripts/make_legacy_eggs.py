"""Run with quail 0.2.2 (deepdish). Writes real legacy .egg/.fegg files plus a
pickle of the plain-Python contents each one was saved from (ground truth)."""
import os, sys, pickle, warnings
warnings.simplefilter('ignore')
import numpy as np
import quail
from quail.helpers import df2list

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
truth = {}


def record(name, egg, **save_kw):
    egg.save(os.path.join(out, name), **save_kw)
    truth[name] = {
        'pres': df2list(egg.pres), 'rec': df2list(egg.rec),
        'dist_funcs': egg.dist_funcs, 'subjgroup': egg.subjgroup,
        'subjname': egg.subjname, 'listgroup': egg.listgroup,
        'listname': egg.listname, 'date_created': egg.date_created,
        'meta': egg.meta,
    }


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

# 3. same, saved without compression and with zlib
e = quail.Egg(pres=pres, rec=rec)
record('features_nocomp', e, compression=None)
record('features_zlib', e, compression='zlib')

# 4. array-valued features (naturalistic style)
rng = np.random.RandomState(0)
npres = [[[{'item': i, 'topics': rng.rand(4)} for i in range(5)]]]
nrec = [[[{'item': i, 'topics': rng.rand(4)} for i in range(3)]]]
record('arrays', quail.Egg(pres=npres, rec=nrec))

# 5. fried egg
fe = quail.Egg(pres=pres, rec=rec).analyze('spc')
try:
    fe.save(os.path.join(out, 'spc_asis'))
    print('fegg save as returned by analyze: OK')
except Exception as err:
    print('fegg save as returned by analyze FAILED:', repr(err))
fe.meta = {}
fe.save(os.path.join(out, 'spc'))
truth['spc.fegg'] = {'data_values': fe.data.values, 'data_index': list(fe.data.index),
                     'data_columns': list(fe.data.columns), 'analysis': fe.analysis,
                     'list_length': fe.list_length, 'n_lists': fe.n_lists,
                     'n_subjects': fe.n_subjects, 'position': fe.position,
                     'date_created': fe.date_created, 'meta': fe.meta}

with open(os.path.join(out, 'truth.pkl'), 'wb') as f:
    pickle.dump(truth, f, protocol=2)
print(sorted(os.listdir(out)))
for n in sorted(os.listdir(out)):
    print(n, os.path.getsize(os.path.join(out, n)))
