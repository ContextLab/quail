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


SHARED_NOTES = [
    "Recalled items carry 'recall_type': 'correct', 'prior-list', 'extra-list' or 'intrusion' (an "
    "intrusion whose kind the data do not code), and 'intrusion_lag' (lists back, prior-list "
    "intrusions only). An intrusion whose word the data do not give has the item '%s'. Repeats "
    "are kept as repeated recalls." % common.INTRUSION,
    "Subjects are numbered 0..n-1 in the egg in order of first appearance in the file; "
    "meta['subjects'] gives the original labels and meta['lists'] the list-level fields of every "
    "list of every subject.",
]


def _times_note(checks):
    return ('Recall times: %(lists_with_negative_time)d list(s) have a negative time and '
            '%(lists_with_decreasing_time)d list(s) have times that decrease within the list; '
            '%(responses_without_time)d response(s) have no time (NaN).' % checks)


def _source_meta(name, archive, experiment):
    src = ARCHIVES[archive]
    return dict(name=name, archive=archive, experiment=experiment, citation=src['citation'],
                source_url=src['source_url'], wayback_timestamp=src['wayback_timestamp'],
                sha256=src['sha256'])


def _load_part(part, raw):
    archive, experiment, family, loader = specs.PARTS[part]
    if not os.path.isdir(os.path.join(raw, archive)):
        raise FileNotFoundError('no folder %s in %s' % (archive, raw))
    out = loader(raw)
    return out, out.get('repeat_codes', specs.REPEAT_CODES[family])


def convert_part(part, raw):
    """Reads one part (specs.PARTS) into an egg of its own.  Returns (egg, trials,
    repeat_codes).  A study of one part is converted this way; the parts of a study of
    several parts are combined by `convert` (and each is converted alone, with this
    function, by the tests that compare the combined egg with its parts)."""
    archive, experiment = specs.PARTS[part][:2]
    out, repeat_codes = _load_part(part, raw)
    trials = out['trials']
    checks = common.time_checks(trials)
    notes = list(out['notes']) + SHARED_NOTES
    if checks['lists_with_times']:
        notes.append(_times_note(checks))
    meta = _source_meta(part, archive, experiment)
    meta.update(items=out['items'], conversion_notes=notes, time_checks=checks)
    meta.update(out.get('meta_extra', {}))
    # date_created is the time of the archive snapshot, so that the egg file depends only
    # on the archive and the code (not on when the conversion ran)
    egg = common.build_egg(trials, meta, list_features=out.get('list_features', ()),
                           date_created=snapshot_date(ARCHIVES[archive]['wayback_timestamp']))
    return egg, trials, repeat_codes


def convert(name, raw):
    """Reads one egg of specs.EGGS.  Returns (egg, trials, repeat_codes)."""
    if name not in specs.STUDIES:
        return convert_part(name, raw)
    study = specs.STUDIES[name]
    archive = specs.EGGS[name][0]
    trials, notes, list_features, items, repeat_codes, extra = [], [], [], set(), set(), {}
    part_notes = []
    for part, condition, group in study['parts']:
        if specs.PARTS[part][0] != archive:
            raise ValueError('%s: the parts come from different archives' % name)
        out, codes = _load_part(part, raw)
        repeat_codes.add(tuple(codes))
        items.add(out['items'])
        list_features += [k for k in out.get('list_features', ()) if k not in list_features]
        for t in out['trials']:
            # subjects of different between-subject conditions are different people, even
            # where the files use the same subject numbers
            t['key'] = (condition, t['subject'])
            t['condition'] = condition
            t['listgroup'] = group(t['info']) if callable(group) else group
            trials.append(t)
        if group is None:
            label = condition
        elif callable(group):
            label = part if condition is None else '%s, all lists' % condition
        else:
            label = group if condition is None else '%s, %s' % (condition, group)
        part_notes.append((label, out['notes']))
        for k, v in out.get('meta_extra', {}).items():
            extra.setdefault(k, {})[label] = v
    if len(repeat_codes) != 1 or len(items) != 1:
        raise ValueError('%s: the parts differ in repeat codes or kind of items' % name)
    if study.get('order'):
        # each subject's lists in the order in which they were run
        subjects, grouped = common.group_by_subject(trials)
        trials = [t for sub in grouped for t in sorted(sub, key=study['order'])]
    subjects, grouped = common.group_by_subject(trials)
    conditions = [sub[0]['condition'] for sub in grouped]
    has_lists = any(group is not None for _, _, group in study['parts'])
    labels = [[t['listgroup'] for t in sub] for sub in grouped]
    n_lists = max(len(sub) for sub in grouped)

    # notes: the design first, then the notes of every part (a note shared by all parts once)
    design = {'between': 'between-subject conditions', 'within': 'within-subject conditions',
              'mixed': 'between- and within-subject conditions'}[study['design']]
    notes.append('One egg for the whole study (%s), combined from %d parts of the archive: %s.'
                 % (design, len(study['parts']), '; '.join(
                     '%s (%s)' % (part, specs.PARTS[part][1]) for part, _, _ in study['parts'])))
    notes.append('How the archive shows the design: ' + study['evidence'])
    notes += ['From the paper: ' + n for n in study.get('paper_notes', ())]
    if any(c is not None for c in conditions):
        notes.append("meta['condition'] gives the between-subject condition of each subject (%s). "
                     "Subjects of different conditions are different subjects of the egg even "
                     "where their files use the same subject number; meta['subjects'] keeps the "
                     "numbers of the files. Group them with "
                     "egg.analyze(..., subjgroup=egg.meta['condition'])."
                     % ', '.join(repr(c) for c in dict.fromkeys(conditions)))
    if has_lists:
        notes.append("meta['listgroup'] gives the within-subject condition of each list of each "
                     "subject (%s; None for the empty rows of subjects with fewer lists). "
                     "Analyze them with egg.analyze(..., listgroup=egg.meta['listgroup'])."
                     % ', '.join(repr(g) for g in dict.fromkeys(x for row in labels for x in row)))
        if study.get('order'):
            notes.append("Each subject's lists are in the order in which they were run "
                         '(session, then trial number).')
        else:
            notes.append("Each subject's lists are in the order of the parts listed above, and "
                         'within a part in the order of the file.')
    lengths = sorted({t['n_pos'] for t in trials})
    if len(lengths) > 1:
        notes.append('List lengths differ between conditions (%s); shorter lists are padded with '
                     'empty positions, which the analyses leave out.'
                     % ', '.join(str(n) for n in lengths))
    common_notes = [n for n in part_notes[0][1] if all(n in pn for _, pn in part_notes[1:])]
    for label, pn in part_notes:
        notes += ['[%s] %s' % (label, n) for n in pn if n not in common_notes]
    notes += common_notes + SHARED_NOTES
    checks = common.time_checks(trials)
    if checks['lists_with_times']:
        notes.append(_times_note(checks))

    meta = _source_meta(name, archive, study['experiment'])
    meta.update(items=items.pop(), design=study['design'], conversion_notes=notes,
                time_checks=checks)
    if study.get('paper_notes'):
        meta['paper_notes'] = list(study['paper_notes'])
    if any(c is not None for c in conditions):
        meta['condition'] = conditions
    if has_lists:
        meta['listgroup'] = [row + [None] * (n_lists - len(row)) for row in labels]
    for k, by_part in extra.items():
        values = list(by_part.values())
        meta[k] = values[0] if all(v == values[0] for v in values) else by_part
    egg = common.build_egg(trials, meta, list_features=list_features,
                           date_created=snapshot_date(ARCHIVES[archive]['wayback_timestamp']))
    return egg, trials, repeat_codes.pop()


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
