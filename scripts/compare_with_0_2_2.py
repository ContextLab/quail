"""Compares the results of two quail versions on the same data

The script runs under the released quail 0.2.2 (Python 3.9) and under the
current code. It has three modes:

    python compare_with_0_2_2.py --export-items items.json
        (current quail only) writes the presented and recalled words of a
        subset of the hosted Murdock (1962) and Polyn et al. (2009) data
        (quail.datasets; downloaded), which quail 0.2.2 does not ship, so
        that both versions can build eggs from the same words.

    python compare_with_0_2_2.py --dump out.json [--items items.json]
        computes a fixed set of results with whichever quail is importable
        and writes them as JSON. Where a call raises, the exception text is
        recorded instead of a number.

        With --naturalistic EGG, the 'naturalistic' rows use the egg in that
        file instead of the bundled one: quail 0.3.0 bundles a different
        data set under that name, so for a comparison of the code the
        current version is given the egg that 0.2.2 bundles (it is
        quail/data/naturalistic.egg of commit a537ff5^ in the repository),
        loaded as 0.3.0 loaded it while it was bundled.

    python compare_with_0_2_2.py --compare a.json b.json [--all]
        prints a table of the values that differ (with --all, every value).

Run the released version from outside the repository and with ``-I``,
otherwise Python imports the working tree:

    cd /tmp && /path/to/quail-0.2.2/bin/python -I \
        /path/to/quail/scripts/compare_with_0_2_2.py --dump old.json

Nothing here uses random numbers except two cases that are marked as seeded:
the permutation-corrected clustering of one synthetic list
(``numpy.random.seed(0)``) and the bootstrapped error bars of a figure, which
are drawn twice to see whether they repeat.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import warnings

import numpy as np

MURD62_SUBJECTS_PER_CONDITION = 2
CMR_SUBJECTS = 5


# ----------------------------------------------------------------------------
# helpers


def _is_missing(x):
    if x is None:
        return True
    try:
        return bool(isinstance(x, float) and math.isnan(x))
    except TypeError:
        return False


def _item_of(cell):
    """The item of one cell of egg.pres or egg.rec (None when empty)"""
    if isinstance(cell, dict):
        cell = cell.get('item')
    if _is_missing(cell):
        return None
    if isinstance(cell, np.generic):
        cell = cell.item()
    if _is_missing(cell):
        return None
    if isinstance(cell, (list, tuple, np.ndarray)) and len(cell) == 0:
        # the current version loads the empty recall cells of the automatic
        # and manual data with an empty list as the item
        return None
    return _text(cell)


def _text(value):
    """quail 0.2.2 on Python 3 loads the strings of the automatic and manual
    example data as bytes; they are compared as text"""
    return value.decode() if isinstance(value, bytes) else value


def _rows(df):
    """Lists of items, one per (subject, list), trailing empty cells removed"""
    rows = []
    for row in df.values:
        items = [_item_of(c) for c in row]
        while items and items[-1] is None:
            items.pop()
        rows.append(items)
    return rows


def _sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _feature_digest(df, skip=('item', 'temporal', 'Temporal')):
    """A digest of the feature values of all cells, without the item itself
    and without the serial position feature that quail adds"""
    h = hashlib.sha256()
    names = set()
    for row in df.values:
        for cell in row:
            if not isinstance(cell, dict) or _item_of(cell) is None:
                h.update(b'|-')
                continue
            for key in sorted(k for k in cell if k not in skip):
                names.add(key)
                value = cell[key]
                h.update(b'|' + key.encode() + b'=')
                if isinstance(value, np.ndarray) or isinstance(value, (list, tuple)):
                    h.update(np.asarray(value, dtype=float).round(12).tobytes())
                elif isinstance(value, (float, np.floating)):
                    h.update(repr(round(float(value), 12)).encode())
                elif isinstance(value, (int, np.integer)):
                    h.update(repr(int(value)).encode())
                else:
                    h.update(str(_text(value)).encode())
    return h.hexdigest(), sorted(names)


def data_identity(egg):
    pres, rec = _rows(egg.pres), _rows(egg.rec)
    pres_features, names = _feature_digest(egg.pres)
    return {
        'pres_shape': list(egg.pres.shape), 'rec_shape': list(egg.rec.shape),
        'n_pres_items': sum(len(r) for r in pres),
        'n_rec_items': sum(1 for r in rec for i in r if i is not None),
        'pres_items_sha256': _sha(pres), 'rec_items_sha256': _sha(rec),
        'pres_features_sha256': pres_features, 'feature_names': names,
    }


def _num(x):
    x = float(x)
    return None if math.isnan(x) else x


def summarize(result, lagcrp=False):
    """Column means over all rows (NaN skipped) of the table of a result"""
    data = result.data
    values = np.asarray(data.values, dtype=float)
    columns = [str(c) for c in data.columns]
    if lagcrp:
        # an odd number of columns centered on lag 0, in both versions
        half = values.shape[1] // 2
        columns = ['lag %+d' % lag for lag in range(-half, half + 1)]
        columns[half] = 'lag 0'
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for j, name in enumerate(columns):
            column = values[:, j]
            out[name] = {'mean': _num(np.nanmean(column)),
                         'n': int(np.sum(~np.isnan(column))),
                         'n_rows': int(len(column))}
    if values.shape[0] <= 4:
        for name, entry, j in zip(columns, out.values(), range(len(columns))):
            entry['rows'] = [_num(v) for v in values[:, j]]
    return out


def run(results, key, func, **kwargs):
    lagcrp = kwargs.pop('_lagcrp', False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = func()
        results[key] = summarize(result, lagcrp=lagcrp)
    except BaseException as e:   # 0.2.2 raises bare strings in places
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        results[key] = {'error': '%s: %s' % (type(e).__name__, e)}
    sys.stderr.write('  %s\n' % key)


# ----------------------------------------------------------------------------
# data


def synthetic_eggs(quail):
    """Small eggs, one subject each, that isolate one behavior"""
    words = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    return {
        # x is not on the list: a -> x -> c -> d
        'synthetic: intrusion (a x c d)':
            quail.Egg(pres=[[words]], rec=[[['a', 'x', 'c', 'd']]]),
        # the same recalls without the intrusion
        'synthetic: no intrusion (a c d)':
            quail.Egg(pres=[[words]], rec=[[['a', 'c', 'd']]]),
        # two recalls: one transition
        'synthetic: two recalls (a b)':
            quail.Egg(pres=[[words]], rec=[[['a', 'b']]]),
        # one recall: no transition
        'synthetic: one recall (a)':
            quail.Egg(pres=[[words]], rec=[[['a']]]),
        # a repeated recall: a -> b -> a -> c
        'synthetic: repetition (a b a c)':
            quail.Egg(pres=[[words]], rec=[[['a', 'b', 'a', 'c']]]),
        # a is presented at positions 1 and 4 and recalled twice
        'synthetic: item presented twice (a b c a e f g h; recalls a b a)':
            quail.Egg(pres=[[['a', 'b', 'c', 'a', 'e', 'f', 'g', 'h']]],
                      rec=[[['a', 'b', 'a']]]),
        # lists of 4 and of 8 items, half of each recalled
        'synthetic: lists of 4 and 8 items':
            quail.Egg(pres=[[words[:4], words]],
                      rec=[[['a', 'b'], ['a', 'b', 'c', 'd']]]),
    }


MURDOCK = ['Murd62a-ll10pr2', 'Murd62a-ll15pr2', 'Murd62a-ll20pr1',
           'Murd62a-ll20pr2', 'Murd62a-ll30pr1', 'Murd62a-ll40pr1']


def export_items(quail, path):
    out = {}
    eggs = [quail.datasets.load_dataset(name).crack(
        subjects=list(range(MURD62_SUBJECTS_PER_CONDITION))) for name in MURDOCK]
    egg = quail.stack_eggs(eggs)
    subjects = list(dict.fromkeys(i[0] for i in egg.pres.index))
    out['Murdock subset'] = _export(egg, subjects)
    out['Murdock subset']['note'] = (
        'first %d subjects of each of the hosted Murdock (1962) conditions %s'
        % (MURD62_SUBJECTS_PER_CONDITION, ', '.join(MURDOCK)))
    egg = quail.datasets.load_dataset('PolyEtal09b')
    subjects = list(dict.fromkeys(i[0] for i in egg.pres.index))
    out['PolyEtal09b subset'] = _export(egg, subjects[:CMR_SUBJECTS])
    out['PolyEtal09b subset']['note'] = 'first %d subjects of PolyEtal09b' % CMR_SUBJECTS
    with open(path, 'w') as f:
        json.dump(out, f)
    for name, d in out.items():
        print('%s: %d subjects, %s' % (name, len(d['pres']), d['note']))


def _export(egg, subjects):
    pres, rec = [], []
    for s in subjects:
        pres.append(_rows(egg.pres.loc[s]))
        rec.append([[i for i in r if i is not None]
                    for r in _rows(egg.rec.loc[s])])
    return {'pres': pres, 'rec': rec}


# ----------------------------------------------------------------------------
# the measurements


def _old_naturalistic(quail, path):
    """The naturalistic egg that quail 0.2.2 bundles, loaded as quail 0.3.0
    loaded it while it was bundled: the 'temporal' values of the recalled
    items (their output positions) are dropped, so that each recalled item
    gets the serial position of the presented item it is"""
    import joblib   # a file of this repository's history, see --naturalistic
    saved = joblib.load(path)
    saved['rec'] = [[[{k: v for k, v in cell.items() if k != 'temporal'}
                      if isinstance(cell, dict) else cell for cell in lst]
                     for lst in sub] for sub in saved['rec']]
    return quail.Egg(**saved).crack()


def dump(quail, path, items_path=None, naturalistic=None):
    import importlib.metadata as metadata
    out = {
        'quail_version': metadata.version('quail'),
        'quail_file': quail.__file__,
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'data': {}, 'results': {}, 'figures': {},
    }
    res = out['results']
    analyze = quail.analyze

    eggs = {}
    for name in ('automatic', 'manual', 'naturalistic'):
        try:
            if name == 'naturalistic' and naturalistic:
                eggs[name] = _old_naturalistic(quail, naturalistic)
            else:
                eggs[name] = quail.load_example_data(name)
            out['data'][name] = data_identity(eggs[name])
        except Exception as e:
            out['data'][name] = {'error': '%s: %s' % (type(e).__name__, e)}

    for name in ('automatic', 'manual'):
        if name not in eggs:
            continue
        egg = eggs[name]
        for analysis in ('accuracy', 'spc', 'pfr', 'lagcrp', 'temporal',
                         'fingerprint'):
            run(res, '%s | %s' % (name, analysis),
                lambda: analyze(egg, analysis=analysis),
                _lagcrp=analysis == 'lagcrp')

    if 'naturalistic' in eggs:
        egg = eggs['naturalistic']
        for analysis in ('accuracy', 'spc', 'pfr', 'lagcrp', 'temporal',
                         'fingerprint'):
            run(res, 'naturalistic | %s' % analysis,
                lambda: analyze(egg, analysis=analysis),
                _lagcrp=analysis == 'lagcrp')
            run(res, "naturalistic | %s, match='best'" % analysis,
                lambda: analyze(egg, analysis=analysis, match='best'),
                _lagcrp=analysis == 'lagcrp')
            run(res, "naturalistic | %s, match='best', features=['topics']"
                % analysis,
                lambda: analyze(egg, analysis=analysis, match='best',
                                features=['topics']),
                _lagcrp=analysis == 'lagcrp')
        for analysis in ('accuracy', 'spc', 'pfr', 'lagcrp', 'fingerprint'):
            run(res, "naturalistic | %s, match='smooth', features=['topics']"
                % analysis,
                lambda: analyze(egg, analysis=analysis, match='smooth',
                                features=['topics']),
                _lagcrp=analysis == 'lagcrp')
        for analysis in ('accuracy', 'lagcrp'):
            run(res, "naturalistic | %s, match='smooth', features=['topics'], "
                "distance='correlation'" % analysis,
                lambda: analyze(egg, analysis=analysis, match='smooth',
                                features=['topics'], distance='correlation'),
                _lagcrp=analysis == 'lagcrp')

    for name, egg in synthetic_eggs(quail).items():
        out['data'][name] = data_identity(egg)
        for analysis in ('accuracy', 'spc', 'lagcrp', 'temporal'):
            run(res, '%s | %s' % (name, analysis),
                lambda: analyze(egg, analysis=analysis),
                _lagcrp=analysis == 'lagcrp')

    def permuted():
        np.random.seed(0)
        return analyze(eggs_one, analysis='temporal', permute=True, n_perms=10)
    eggs_one = synthetic_eggs(quail)['synthetic: one recall (a)']
    run(res, 'synthetic: one recall (a) | temporal, permute=True, '
        'n_perms=10 (seeded)', permuted)

    if items_path:
        with open(items_path) as f:
            items = json.load(f)
        for name, d in items.items():
            try:
                egg = quail.Egg(pres=d['pres'], rec=d['rec'])
                out['data'][name] = data_identity(egg)
            except Exception as e:
                out['data'][name] = {'error': '%s: %s' % (type(e).__name__, e)}
                continue
            for analysis in ('accuracy', 'spc', 'pfr', 'lagcrp', 'temporal'):
                run(res, '%s | %s' % (name, analysis),
                    lambda: analyze(egg, analysis=analysis),
                    _lagcrp=analysis == 'lagcrp')

    if 'automatic' in eggs:
        out['figures'] = figures(quail, eggs['automatic'])

    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('quail %s (%s), python %s: %d results written to %s'
          % (out['quail_version'], out['quail_file'], out['python'],
             len(res), path))


def figures(quail, egg):
    """Line colors and error bands of the serial position curve of two groups
    of lists, drawn twice with the default arguments"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    import seaborn
    out = {'matplotlib': matplotlib.__version__, 'seaborn': seaborn.__version__}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = quail.analyze(egg, analysis='spc',
                                   listgroup=['early'] * 4 + ['late'] * 4)
            drawn = []
            for _ in range(2):
                fig, ax = plt.subplots()
                quail.plot(result, ax=ax, show=False)
                lines = [l for l in ax.lines if len(l.get_xdata()) > 1]
                bands = [np.asarray(p.vertices, dtype=float)
                         for c in ax.collections for p in c.get_paths()]
                drawn.append({
                    'colors': [to_hex(l.get_color()) for l in lines],
                    'band_sha256': hashlib.sha256(
                        b''.join(b.round(10).tobytes() for b in bands)
                    ).hexdigest(),
                    'n_bands': len(bands),
                    'band_first_upper': (float(bands[0][:, 1].max())
                                         if bands else None),
                })
                plt.close(fig)
        out['spc, two groups of lists: line colors'] = drawn[0]['colors']
        out['spc, two groups of lists: number of error bands'] = drawn[0]['n_bands']
        out['spc, two groups of lists: error bands identical in two calls'] = (
            drawn[0]['band_sha256'] == drawn[1]['band_sha256'])
        out['spc, two groups of lists: highest point of first error band, '
            'call 1 and call 2'] = [drawn[0]['band_first_upper'],
                                    drawn[1]['band_first_upper']]
    except Exception as e:
        out['error'] = '%s: %s' % (type(e).__name__, e)
    return out


# ----------------------------------------------------------------------------
# comparison


def _fmt(entry):
    if entry is None:
        return '(not computed)'
    if 'error' in entry:
        return entry['error']
    mean = entry['mean']
    text = 'NaN' if mean is None else '%.4f' % mean
    if entry['n'] != entry['n_rows']:
        text += ' (n=%d of %d)' % (entry['n'], entry['n_rows'])
    return text


def _same(a, b, tol=5e-5):
    if a is None or b is None or 'error' in a or 'error' in b:
        return False
    if a['mean'] is None or b['mean'] is None:
        return a['mean'] is None and b['mean'] is None and a['n'] == b['n']
    return abs(a['mean'] - b['mean']) < tol and a['n'] == b['n']


def compare(path_a, path_b, show_all=False):
    with open(path_a) as f:
        a = json.load(f)
    with open(path_b) as f:
        b = json.load(f)
    va, vb = a['quail_version'], b['quail_version']
    print('A: quail %s, python %s, numpy %s (%s)'
          % (va, a['python'], a['numpy'], a['quail_file']))
    print('B: quail %s, python %s, numpy %s (%s)'
          % (vb, b['python'], b['numpy'], b['quail_file']))

    print('\nData')
    for name in a['data']:
        da, db = a['data'][name], b['data'].get(name)
        if db is None or 'error' in da or 'error' in db:
            print('  %-36s %s | %s' % (name, da.get('error', 'ok'),
                                       (db or {}).get('error', 'missing')))
            continue
        checks = [k for k in ('pres_items_sha256', 'rec_items_sha256',
                              'pres_features_sha256', 'n_pres_items',
                              'n_rec_items') if da[k] != db[k]]
        print('  %-36s %s (%d presented, %d recalled items; features %s)'
              % (name, 'DIFFERENT: ' + ', '.join(checks) if checks else
                 'same presented items, recalled items and feature values',
                 da['n_pres_items'], da['n_rec_items'],
                 ', '.join(da['feature_names']) or 'none'))

    print('\nResults (mean over all rows of the result, NaN skipped)')
    print('|%s|%s|%s|%s|' % ('call', 'value', va, vb))
    print('|-|-|-|-|')
    n_same = n_diff = 0
    unchanged = []
    for key in a['results']:
        ra, rb = a['results'][key], b['results'].get(key)
        if rb is None:
            continue
        if 'error' in ra or 'error' in rb:
            n_diff += 1
            print('|%s|(call)|%s|%s|' % (
                key, ra.get('error') or 'runs', rb.get('error') or 'runs'))
            if 'error' in ra and 'error' not in rb:
                for col, eb in rb.items():
                    if col == 'lag 0':
                        continue
                    if len(rb) <= 12 or show_all:
                        print('|%s|%s|%s|%s|' % (key, col, 'error', _fmt(eb)))
            continue
        columns = list(ra) + [c for c in rb if c not in ra]
        differing = [c for c in columns
                     if not _same(ra.get(c), rb.get(c))]
        if not differing:
            unchanged.append(key)
        for col in columns:
            same = col not in differing
            n_same += same
            n_diff += not same
            if show_all or not same:
                print('|%s|%s|%s|%s|' % (key, col, _fmt(ra.get(col)),
                                         _fmt(rb.get(col))))
    print('\n%d values differ, %d are the same to 4 decimals.'
          % (n_diff, n_same))
    print('Calls whose values are all the same:')
    for key in unchanged:
        print('  ' + key)

    print('\nFigures')
    for key in sorted(set(a['figures']) | set(b['figures'])):
        print('  %s:\n    %s: %s\n    %s: %s'
              % (key, va, a['figures'].get(key), vb, b['figures'].get(key)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--export-items', metavar='ITEMS_JSON')
    parser.add_argument('--dump', metavar='OUT_JSON')
    parser.add_argument('--items', metavar='ITEMS_JSON')
    parser.add_argument('--naturalistic', metavar='EGG')
    parser.add_argument('--compare', nargs=2, metavar=('A_JSON', 'B_JSON'))
    parser.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if args.compare:
        compare(args.compare[0], args.compare[1], show_all=args.all)
        return
    if not (args.dump or args.export_items):
        parser.error('one of --export-items, --dump, --compare is needed')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        import quail
    if args.export_items:
        export_items(quail, args.export_items)
    if args.dump:
        dump(quail, args.dump, args.items, args.naturalistic)


if __name__ == '__main__':
    main()
