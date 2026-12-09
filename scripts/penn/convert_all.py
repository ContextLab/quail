"""Converts the Penn Computational Memory Lab archive datasets to quail eggs.

    python scripts/penn/convert_all.py --raw <unpacked dir> --out <dir> [--only NAME ...]
        [--allow-dirty]

<unpacked dir> holds one folder per archive (HealKaha15/, PolyEtal09/, ...),
each the unpacked .tgz (scripts/penn/fetch_archives.py makes it).  Writes
<out>/<egg name>.egg, <out>/eggs.json (the table egg name -> archive, experiment,
citation, validation numbers) and <out>/provenance.json (quail commit, Python and
package versions, the archives used).

The eggs depend only on the archives and the quail commit: the conversion refuses to
run when the quail tree has uncommitted changes that affect the output (see
provenance.REPRO_PATHS), unless --allow-dirty is given; provenance.json then says
"reproducible": false and the eggs must not be uploaded.  See REPRODUCE.md.
"""
import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
# the quail of this tree (the recorded commit), not an installed one
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import common  # noqa: E402
import provenance  # noqa: E402
import specs  # noqa: E402
from archives import ARCHIVES  # noqa: E402


def snapshot_date(timestamp):
    """Wayback timestamp YYYYMMDDhhmmss -> 'YYYY-MM-DDThh:mm:ssZ'."""
    t = timestamp
    return '%s-%s-%sT%s:%s:%sZ' % (t[:4], t[4:6], t[6:8], t[8:10], t[10:12], t[12:14])


def convert(name, raw):
    """Reads one experiment.  Returns (egg, trials, repeat_codes)."""
    archive, experiment, family, loader = specs.EGGS[name]
    if not os.path.isdir(os.path.join(raw, archive)):
        raise FileNotFoundError('no folder %s in %s' % (archive, raw))
    out = loader(raw)
    trials = out['trials']
    src = ARCHIVES[archive]
    checks = common.time_checks(trials)
    notes = list(out['notes'])
    notes.append("Recalled items carry 'recall_type': 'correct', 'prior-list', 'extra-list' or "
                 "'intrusion' (an intrusion whose kind the data do not code), and 'intrusion_lag' "
                 "(lists back, prior-list intrusions only). An intrusion whose word the data do "
                 "not give has the item '%s'. Repeats are kept as repeated recalls."
                 % common.INTRUSION)
    notes.append("Subjects are numbered 0..n-1 in the egg in order of first appearance in the "
                 "file; meta['subjects'] gives the original labels and meta['lists'] the "
                 "list-level fields of every list of every subject.")
    if checks['lists_with_times']:
        notes.append('Recall times: %(lists_with_negative_time)d list(s) have a negative time and '
                     '%(lists_with_decreasing_time)d list(s) have times that decrease within the '
                     'list; %(responses_without_time)d response(s) have no time (NaN).' % checks)
    meta = dict(name=name, archive=archive, experiment=experiment,
                citation=src['citation'], source_url=src['source_url'],
                wayback_timestamp=src['wayback_timestamp'], sha256=src['sha256'],
                items=out['items'], conversion_notes=notes, time_checks=checks)
    meta.update(out.get('meta_extra', {}))
    # date_created is the time of the archive snapshot, so that the egg file depends only
    # on the archive and the code (not on when the conversion ran)
    egg = common.build_egg(trials, meta, list_features=out.get('list_features', ()),
                           date_created=snapshot_date(src['wayback_timestamp']))
    return egg, trials, out.get('repeat_codes', specs.REPEAT_CODES[family])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--raw', required=True, help='folder with the unpacked archives')
    ap.add_argument('--out', required=True, help='folder to write the eggs to')
    ap.add_argument('--only', nargs='*', help='egg names to convert (default: all)')
    ap.add_argument('--allow-dirty', action='store_true',
                    help='run even if the quail tree has uncommitted changes (the eggs are then '
                         'marked not reproducible and must not be uploaded)')
    args = ap.parse_args(argv)
    state = provenance.require_clean(args.allow_dirty, 'convert_all.py')
    warnings.simplefilter('ignore')
    os.makedirs(args.out, exist_ok=True)
    names = args.only or list(specs.EGGS)
    unknown = [n for n in names if n not in specs.EGGS]
    if unknown:
        raise SystemExit('unknown egg names: %s' % ', '.join(unknown))
    table_path = os.path.join(args.out, 'eggs.json')
    table = json.load(open(table_path)) if os.path.exists(table_path) else {}
    prov_path = os.path.join(args.out, 'provenance.json')
    prov = write_provenance(prov_path, state, names, table)
    failed = []
    for name in names:
        t0 = time.time()
        try:
            egg, trials, repeat_codes = convert(name, args.raw)
            result = common.validate(egg, trials, repeat_codes)
            size = common.save_and_reload(egg, os.path.join(args.out, name + '.egg'))
        except Exception as e:  # keep going, report at the end
            failed.append(name)
            print('%-24s FAILED: %s: %s' % (name, type(e).__name__, e), flush=True)
            continue
        n_lists = result['n_lists']
        row = dict(archive=egg.meta['archive'], experiment=egg.meta['experiment'],
                   citation=egg.meta['citation'], items=egg.meta['items'],
                   recall_times=egg.get_rec_onsets() is not None, file_bytes=size,
                   time_checks=egg.meta['time_checks'], **result)
        table[name] = row
        print('%-24s subj %3d  lists %s  LL %s  acc %.4f  intr %d  rep %d  times %s  %.1f MB  (%.0f s)'
              % (name, result['n_subjects'],
                 n_lists[0] if len(set(n_lists)) == 1 else '%d-%d' % (min(n_lists), max(n_lists)),
                 result['list_lengths'], result['accuracy'], result['n_intrusions'],
                 result['n_repeats'], row['recall_times'], size / 1e6, time.time() - t0), flush=True)
        with open(table_path, 'w') as f:
            json.dump(table, f, indent=1)
            f.write('\n')
    if failed:
        print('FAILED:', ', '.join(failed))
        return 1
    print('quail commit %s%s; provenance: %s'
          % (prov['quail_commit'], '' if prov['reproducible'] else ' (NOT REPRODUCIBLE: '
             'uncommitted changes)', prov_path))
    return 0


def write_provenance(path, state, names, table):
    """Writes <out>/provenance.json.  Eggs already in the folder (from an earlier run with
    --only) must come from the same commit."""
    prov = dict(quail_commit=state['commit'], quail_commit_date=state['commit_date'],
                reproducible=not state['dirty'], uncommitted_changes=state['dirty'],
                environment=provenance.environment(), eggs={})
    if os.path.exists(path):
        old = json.load(open(path))
        if (old.get('quail_commit'), old.get('reproducible')) != (prov['quail_commit'],
                                                                 prov['reproducible']) and table:
            raise SystemExit('%s holds eggs converted at quail commit %s (reproducible: %s); '
                             'convert into an empty folder' % (os.path.dirname(path),
                                                              old.get('quail_commit'),
                                                              old.get('reproducible')))
        if old.get('environment') != prov['environment'] and table:
            raise SystemExit('%s holds eggs converted with other package versions (%s); '
                             'convert into an empty folder' % (os.path.dirname(path),
                                                              old.get('environment')))
        prov['eggs'] = old.get('eggs', {})
    for name in names:
        archive, experiment = specs.EGGS[name][:2]
        src = ARCHIVES[archive]
        prov['eggs'][name] = dict(archive=archive, experiment=experiment,
                                  source_url=src['source_url'],
                                  wayback_timestamp=src['wayback_timestamp'],
                                  archive_sha256=src['sha256'])
    prov['eggs'] = dict(sorted(prov['eggs'].items()))
    with open(path, 'w') as f:
        json.dump(prov, f, indent=1)
        f.write('\n')
    return prov


if __name__ == '__main__':
    sys.exit(provenance.main_guard(main))
