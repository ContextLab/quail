"""Converts the Penn Computational Memory Lab archive datasets to quail eggs.

    python scripts/penn/convert_all.py --raw <unpacked dir> --out <dir> [--only NAME ...]

<unpacked dir> holds one folder per archive (HealKaha15/, PolyEtal09/, ...),
each the unpacked .tgz.  Writes <out>/<egg name>.egg and <out>/eggs.json (the
table egg name -> archive, experiment, citation, validation numbers).
"""
import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import specs  # noqa: E402
from archives import ARCHIVES  # noqa: E402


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
    egg = common.build_egg(trials, meta, list_features=out.get('list_features', ()))
    return egg, trials, out.get('repeat_codes', specs.REPEAT_CODES[family])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--raw', required=True, help='folder with the unpacked archives')
    ap.add_argument('--out', required=True, help='folder to write the eggs to')
    ap.add_argument('--only', nargs='*', help='egg names to convert (default: all)')
    args = ap.parse_args(argv)
    warnings.simplefilter('ignore')
    os.makedirs(args.out, exist_ok=True)
    names = args.only or list(specs.EGGS)
    table_path = os.path.join(args.out, 'eggs.json')
    table = json.load(open(table_path)) if os.path.exists(table_path) else {}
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
    if failed:
        print('FAILED:', ', '.join(failed))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
