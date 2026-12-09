"""Shared code of the Penn archive -> quail egg converters.

Every format-family module (matstruct.py, textblock.py, slfiles.py) turns the
raw files of one experiment into a list of *trials*; `build_egg` turns the
trials into a quail.Egg and `validate` compares the egg with numbers computed
directly from the raw recall codes.

A trial is a dict:

    subject : the subject label used in the raw data
    info    : dict of things that are true of the whole list (session, trial
              number, condition, ...).  Stored in meta['lists']; the keys
              named in `list_features` are also copied into every item.
    pres    : list of dicts, one per presented item: {'item': str, ...features}
    resp    : list of dicts, one per response in output order:
                pos   : 1-based serial position of the recalled item on this
                        list, or None for an intrusion
                item  : for intrusions, the word/code if the data give one
                        (else None -> INTRUSION)
                kind  : 'correct', 'prior-list', 'extra-list' or 'intrusion'
                        (= an intrusion whose kind the data do not code)
                lag   : for prior-list intrusions, how many lists back (or None)
                time  : seconds from the start of the recall period (or NaN)
                extra : dict of more keys for the recalled item (optional)
                feats : dict of item features known for an intrusion (optional)
    raw     : the raw recall codes of the trial, untouched (padding removed),
              as a list of ints: positive = serial position; `repeat_codes`
              mark repeats; every other value is an intrusion.
    n_pos   : number of serial positions (list length) of this trial
    key     : (optional) what identifies the subject when the subject labels of
              the raw data are not unique across the parts of a study (see
              specs.STUDIES); default: subject
"""
import math
import os

import numpy as np

CONVERTER_VERSION = '0.1.0'
INTRUSION = '<intrusion>'       # item of an intrusion whose word is unknown
NAN = float('nan')


def response(pos=None, item=None, kind='correct', lag=None, time=NAN,
             extra=None, feats=None):
    return dict(pos=pos, item=item, kind=kind, lag=lag, time=time,
                extra=extra or {}, feats=feats or {})


def group_by_subject(trials):
    """trials -> (subject labels in order of first appearance, lists of trials).  Subjects
    are told apart by trial['key'] where trials have one, else by trial['subject']."""
    order, by = [], {}
    for t in trials:
        k = t.get('key', t['subject'])
        if k not in by:
            by[k] = []
            order.append(k)
        by[k].append(t)
    return [by[k][0]['subject'] for k in order], [by[k] for k in order]


def _plain(x):
    """numpy scalars -> Python scalars (keeps eggs free of numpy types)"""
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, bytes):
        x = x.decode()
    return x


def build_egg(trials, meta, list_features=(), with_times=None, date_created=None):
    """
    Builds a quail.Egg from trials.

    Presented items are {'item', 'temporal', ...features}; 'temporal' is the
    0-based serial position, which is what quail.Egg would add itself (it is
    set here so that recalled items carry the position of the item they
    match rather than their output position).  Recalled items are a copy of
    the presented item plus 'recall_type' ('correct', 'prior-list',
    'extra-list', 'intrusion'), 'intrusion_lag' and any `extra` keys.
    Intrusions have the item features set to None ('temporal' NaN) unless the
    data give them.  date_created: stored as the egg's date_created (quail sets the
    current time otherwise, which makes the file differ from run to run).
    """
    import quail

    subjects, grouped = group_by_subject(trials)
    if with_times is None:
        with_times = any(not _isnan(r['time']) for t in trials for r in t['resp'])
    extra_keys = sorted({k for t in trials for r in t['resp'] for k in r['extra']})

    pres, rec, onsets, lists = [], [], [], []
    for sub in grouped:
        p_sub, r_sub, o_sub, l_sub = [], [], [], []
        for t in sub:
            shared = {k: _plain(t['info'].get(k)) for k in list_features}
            p_list = []
            for i, item in enumerate(t['pres']):
                d = {'item': str(item['item']), 'temporal': i}
                d.update({k: _plain(v) for k, v in item.items() if k != 'item'})
                d.update(shared)
                p_list.append(d)
            feature_keys = [k for k in p_list[0] if k not in ('item',)]
            r_list, o_list = [], []
            for r in t['resp']:
                if r['pos'] is not None:
                    d = dict(p_list[r['pos'] - 1])
                else:
                    d = {'item': INTRUSION if r['item'] is None else str(r['item'])}
                    for k in feature_keys:
                        d[k] = NAN if k == 'temporal' else None
                    d.update(shared)
                    d.update({k: _plain(v) for k, v in r['feats'].items()})
                d['recall_type'] = r['kind']
                d['intrusion_lag'] = _plain(r['lag'])
                for k in extra_keys:
                    d[k] = _plain(r['extra'].get(k))
                r_list.append(d)
                o_list.append(float(r['time']))
            p_sub.append(p_list)
            r_sub.append(r_list)
            o_sub.append(o_list)
            l_sub.append({k: _plain(v) for k, v in t['info'].items()})
        pres.append(p_sub)
        rec.append(r_sub)
        onsets.append(o_sub)
        lists.append(l_sub)

    lengths = sorted({t['n_pos'] for t in trials})
    meta = dict(meta)
    meta.update(
        n_subjects=len(subjects),
        list_length=lengths[0] if len(lengths) == 1 else lengths,
        n_lists_per_subject=[len(s) for s in grouped],
        subjects=[_plain(s) for s in subjects],
        lists=lists,
        converter_version=CONVERTER_VERSION,
        intrusion_item=INTRUSION,
    )
    kwargs = dict(pres=pres, rec=rec, meta=meta, date_created=date_created)
    if with_times:
        kwargs['rec_onsets'] = onsets
    return quail.Egg(**kwargs)


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


# numbers computed from the raw codes -----------------------------------------

def same_item_positions(items):
    """{first position: [later positions]} (1-based) of the items that occur
    more than once in a list of presented items; {} if none does"""
    first, later = {}, {}
    for pos, item in enumerate(items, 1):
        if item in first:
            later.setdefault(first[item], []).append(pos)
        else:
            first[item] = pos
    return later


def kth_presentation(positions, same_item):
    """
    Recalled serial positions with the k-th recall of an item that was
    presented more than once moved to its k-th presentation.

    positions : serial positions (1-based) in order of recall, an item
        presented more than once coded with its first position
    same_item : {first position: [later positions]} or None

    A recall beyond the number of presentations stays at the first position
    (a repeat), as in quail's exact matching.
    """
    if not same_item:
        return list(positions)
    seen, out = {}, []
    for x in positions:
        k = seen.get(x, 0)
        seen[x] = k + 1
        places = [x] + list(same_item.get(x, []))
        out.append(places[k] if k < len(places) else x)
    return out


def raw_summary(trials, repeat_codes=()):
    """
    Counts taken from the raw recall codes only (trial['raw'], trial['n_pos']),
    without looking at the items the converter built.

    A trial of a list on which an item is presented more than once can carry
    trial['same_item'] = {first position: [later positions of the same item]}
    (see same_item_positions).  The file codes every recall of such an item
    with its first position; quail's exact matching takes the k-th recall of
    the item as a recall of its k-th presentation (and a further recall as a
    repeat of the first), so the codes are read the same way here.
    """
    subjects, grouped = group_by_subject(trials)
    n_pos = max(t['n_pos'] for t in trials)
    acc, spc = [], []
    n_intr = n_rep = n_resp = 0
    for sub in grouped:
        a, s = [], []
        for t in sub:
            raw = [int(x) for x in t['raw']]
            n_resp += len(raw)
            positive = [x for x in raw if x > 0]
            if any(x > t['n_pos'] for x in positive):
                raise ValueError('serial position beyond the list length: %r' % (raw,))
            positive = kth_presentation(positive, t.get('same_item'))
            n_rep += sum(1 for x in raw if x in repeat_codes)
            n_rep += len(positive) - len(set(positive))
            n_intr += sum(1 for x in raw if x <= 0 and x not in repeat_codes)
            a.append(len(set(positive)) / t['n_pos'])
            row = np.full(n_pos, np.nan)
            row[:t['n_pos']] = 0
            row[[x - 1 for x in set(positive)]] = 1
            s.append(row)
        acc.append(np.mean(a))
        spc.append(np.nanmean(np.array(s), axis=0))
    return dict(n_subjects=len(subjects), n_lists=[len(s) for s in grouped],
                n_trials=len(trials), n_responses=n_resp,
                list_lengths=sorted({t['n_pos'] for t in trials}),
                accuracy=np.array(acc), spc=np.array(spc),
                n_intrusions=n_intr, n_repeats=n_rep)


def egg_summary(egg):
    """The same numbers, taken from the egg through quail's own analyses"""
    from quail.analysis.recmat import recall_matrix
    n_lists = egg.n_lists
    group = ['all'] * n_lists
    acc = egg.analyze('accuracy', listgroup=group).get_data().values[:, 0]
    spc = egg.analyze('spc', listgroup=group).get_data().values
    recmat = recall_matrix(egg)
    n_intr = n_rep = n_resp = 0
    by_type = {}
    for row, cells in zip(recmat, egg.rec.values):
        n = sum(1 for c in cells if isinstance(c, dict) and not _isnan(c.get('item')))
        n_resp += n
        got = row[:n]
        n_intr += int(np.isnan(got).sum())
        hits = got[~np.isnan(got)]
        n_rep += len(hits) - len(set(hits.tolist()))
        for c in cells[:n]:
            by_type[c['recall_type']] = by_type.get(c['recall_type'], 0) + 1
    present = [sum(1 for c in row if not _isnan(c.get('item'))) for row in egg.pres.values]
    per_subject = np.array(present).reshape(egg.n_subjects, n_lists)
    return dict(n_subjects=egg.n_subjects,
                n_lists=[int((r > 0).sum()) for r in per_subject],
                n_trials=int((np.array(present) > 0).sum()), n_responses=n_resp,
                list_lengths=sorted({p for p in present if p > 0}),
                accuracy=np.asarray(acc, float), spc=np.asarray(spc, float),
                n_intrusions=n_intr, n_repeats=n_rep, by_type=by_type)


def validate(egg, trials, repeat_codes=(), tol=1e-9):
    """
    Compares the egg with the raw codes.  Returns a dict of results; raises
    AssertionError on any mismatch.
    """
    raw = raw_summary(trials, repeat_codes)
    got = egg_summary(egg)
    for key in ('n_subjects', 'n_lists', 'n_trials', 'list_lengths',
                'n_responses', 'n_intrusions', 'n_repeats'):
        assert raw[key] == got[key], '%s: raw %r, egg %r' % (key, raw[key], got[key])
    np.testing.assert_allclose(got['accuracy'], raw['accuracy'], atol=tol, rtol=0)
    np.testing.assert_allclose(got['spc'], raw['spc'], atol=tol, rtol=0, equal_nan=True)
    # grand means over all lists
    w = np.array(raw['n_lists'], float)
    grand_raw = float((raw['accuracy'] * w).sum() / w.sum())
    grand_egg = float((got['accuracy'] * w).sum() / w.sum())
    assert abs(grand_raw - grand_egg) <= tol
    not_correct = sum(v for k, v in got['by_type'].items() if k != 'correct')
    assert not_correct == raw['n_intrusions'], (got['by_type'], raw['n_intrusions'])
    return dict(n_subjects=raw['n_subjects'], n_lists=raw['n_lists'],
                n_trials=raw['n_trials'], list_lengths=raw['list_lengths'],
                n_responses=raw['n_responses'], n_intrusions=raw['n_intrusions'],
                n_repeats=raw['n_repeats'], accuracy=grand_raw,
                spc=np.nanmean(raw['spc'], axis=0).round(4).tolist(),
                recall_types=got['by_type'])


def time_checks(trials):
    """How many lists have recall times that are negative or not in order"""
    n_lists = n_neg = n_dec = n_nan = n_with = 0
    for t in trials:
        times = [r['time'] for r in t['resp']]
        if not times:
            continue
        n_lists += 1
        known = [x for x in times if not _isnan(x)]
        n_with += bool(known)
        n_nan += len(times) - len(known)
        n_neg += any(x < 0 for x in known)
        n_dec += any(b < a for a, b in zip(known, known[1:]))
    return dict(lists_with_responses=n_lists, lists_with_times=n_with,
                lists_with_negative_time=n_neg, lists_with_decreasing_time=n_dec,
                responses_without_time=n_nan)


def same_frames(a, b):
    """DataFrames of dicts (or floats) are equal, NaN == NaN"""
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape or not a.index.equals(b.index):
        return False
    def eq(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if _isnan(x) and _isnan(y):
            return (x is None) == (y is None)
        return x == y
    return all(eq(x, y) for x, y in zip(a.values.ravel(), b.values.ravel()))


def save_and_reload(egg, path):
    """Saves the egg, loads it back and checks that nothing changed"""
    import quail
    egg.save(path)
    back = quail.load_egg(path)
    assert same_frames(egg.pres, back.pres), 'pres changed on reload'
    assert same_frames(egg.rec, back.rec), 'rec changed on reload'
    assert same_frames(egg.get_rec_onsets(), back.get_rec_onsets()), 'rec_onsets changed on reload'
    assert back.meta == egg.meta, 'meta changed on reload'
    return os.path.getsize(path)
