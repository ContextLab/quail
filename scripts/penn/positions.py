"""LohnKaha14b (compound_cueing_data.mat): recall sequences only.

The three structs hold serial positions in output order (-1 = intrusion of
unknown kind, 0 = padding) and no item identities, so the items of the eggs
are the serial positions '1'..'N' as strings.
"""
import os

import numpy as np

import matstruct

MURDOCK_1962 = ('Murdock, B. B. (1962). The serial position effect of free recall. '
                'Journal of Experimental Psychology, 64 (5), 482-488.')
MURDOCK_LABELS = ['Murd62LL_10_PR_2', 'Murd62LL_15_PR_2', 'Murd62LL_20_PR_2',
                  'Murd62LL_20_PR_1', 'Murd62LL_30_PR_1', 'Murd62LL_40_PR_1']


def _path(raw):
    return os.path.join(raw, 'LohnKaha14b', 'LohnKaha12a.data', 'compound_cueing_data.mat')


def _position_items(n_trials, list_length):
    return np.array([[str(j + 1) for j in range(list_length)]] * n_trials, dtype=object)


class _Rows(object):
    """A view of some rows of a struct, with the fields standard_trials needs"""
    def __init__(self, d, rows):
        self.recalls = np.asarray(d.recalls)[rows]
        self.subject = np.asarray(d.subject)[rows]


SHARED_NOTES = [
    'The archive was fetched under the name LohnKaha12a.data.tgz (the page link '
    'LohnKaha14b.data.tgz has no Wayback capture); that it is the data of Lohnas & Kahana (2014) '
    'is inferred from the file name compound_cueing_data.mat. It has no README.',
    "The file holds recall sequences only. Items are the serial positions '1'..'N' as strings "
    '(1-based); there are no words.',
    "-1 in `recalls` is an intrusion; the file has no `intrusions` field, so the kind is unknown "
    "(recall_type 'intrusion', item '<intrusion>'). Repeats are the same position again.",
    'No recall times.',
]


def recode_codes(recalls, ll):
    """Recodes recall codes past the list end (> ll) or undefined (< -1) as intrusions (-1).

    Returns (recoded recalls, {(row, column): original code}, counts)."""
    recalls = np.asarray(recalls).astype(int)
    bad = (recalls > ll) | (recalls < -1)
    recoded = {(int(i), int(j)): int(recalls[i, j]) for i, j in zip(*np.nonzero(bad))}
    counts = {'past_list_end': int((recalls > ll).sum()), 'undefined': int((recalls < -1).sum())}
    return np.where(bad, -1, recalls), recoded, counts


def murdock(raw, label):
    d = matstruct.load(_path(raw), 'data_for_crp')
    expt = np.array([str(x) for x in d.expt])
    rows = np.flatnonzero(expt == label)
    lengths = set(np.asarray(d.list_lengths)[rows].tolist())
    if len(lengths) != 1:
        raise ValueError('%s: list lengths %r' % (label, lengths))
    ll = lengths.pop()
    view = _Rows(d, rows)
    # Correction: a code past the end of the list (> ll) or any code other than -1, 0 and
    # 1..ll becomes an intrusion (-1); the response is kept and its original code is
    # stored in 'source_code'.  The counts go into meta['recoded_codes'].
    view.recalls, recoded, counts = recode_codes(view.recalls, ll)
    trials = matstruct.standard_trials(
        view, pres_words=_position_items(len(rows), ll),
        info=dict(session=np.asarray(d.session)[rows]),
        rec_extra={'source_code': lambda i, j: recoded.get((i, j))})
    notes = ['Recall sequences of one condition of Murdock (1962), as compiled in the struct '
             '`data_for_crp` under the label %s (list length %d; "PR_%s" is presumably the '
             'presentation rate in seconds per item: Murdock (1962) names his conditions 10-2, '
             '15-2, 20-2, 20-1, 30-1 and 40-1; the file does not explain the label).'
             % (label, ll, label.rsplit('_', 1)[1]),
             'meta["citation"] is the citation of the archive the data were taken from; '
             'meta["original_citation"] is the original study (supplied by the converter, it is not '
             'on the archive page).',
             'Each condition has its own 15 subjects (subject numbers 1001-1015, 2001-2015, ... in '
             'the file), 80 lists each (one subject of LL_15_PR_2 has 79).',
             'Checked codes: %(past_list_end)d recall code(s) past the end of the list and '
             '%(undefined)d undefined code(s) (other than -1, 0, 1..N) were found; any such code '
             'is recoded as an intrusion, kept, and its original value stored in the response '
             "key 'source_code' (None otherwise); meta['recoded_codes'] gives the counts." % counts]
    return dict(trials=trials, notes=notes + SHARED_NOTES, items='positions',
                meta_extra={'original_citation': MURDOCK_1962, 'source_label': label,
                            'recoded_codes': counts})


def murdock_loader(label):
    def loader(raw):
        return murdock(raw, label)
    return loader


def lohnas2014_peers(raw):
    d = matstruct.load(_path(raw), 'data_peers')
    n = len(np.asarray(d.subject))
    ll = int(d.list_length)
    trials = matstruct.standard_trials(
        d, pres_words=_position_items(n, ll),
        info=dict(session=np.asarray(d.session), distractor=np.asarray(d.distractor),
                  final_distractor=np.asarray(d.final_distractor)))
    notes = ['PEERS lists of sessions 9-16 (struct `data_peers`), 108 subjects with 72, 84 or 96 '
             'lists.',
             "Features 'distractor' and 'final_distractor' are the fields of the same name, "
             'untouched: values 0, 8000 and 16000, presumably the duration in ms of the distractor '
             'task between items and after the last item (not documented in the archive). The '
             'combinations in the file are (0, 0), (0, 8000), (8000, 8000), (0, 16000) and '
             '(16000, 16000).',
             'The structs `data_for_crl` and the non-Murdock parts of `data_for_crp` (compilations '
             'of other experiments) are not converted.']
    return dict(trials=trials, list_features=['session', 'distractor', 'final_distractor'],
                notes=notes + SHARED_NOTES, items='positions')
