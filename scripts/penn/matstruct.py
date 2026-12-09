"""Penn "behavioral toolbox" .mat structs -> trials (see common.py).

One row per trial; `recalls` holds 1-based serial positions in output order,
right-padded with 0; -1 marks an intrusion (`intrusions` says which kind:
-1 extra-list, n > 0 prior-list from n lists back) and, in the two Polyn
et al. (2009) files only, -2 marks a repeat.  All files are MATLAB v5.
"""
import os

import numpy as np
from scipy.io import loadmat

from common import NAN, response

REPEAT_CODES = (-2,)


def load(path, var='data'):
    return loadmat(path, squeeze_me=True, struct_as_record=False)[var]


def read_pool(path):
    with open(path, encoding='latin-1') as f:
        return [line.strip() for line in f if line.strip()]


def _text(x):
    """A cell of a MATLAB cell array of strings -> str or None (empty cell)"""
    if isinstance(x, str):
        return x.strip() or None
    if isinstance(x, np.ndarray):
        return str(x.item()).strip() if x.size == 1 else None
    return None


def _int(x):
    """Integer value of a cell, or None for NaN"""
    x = float(x)
    return None if np.isnan(x) else int(x)


def standard_trials(d, *, pres_nos=None, pres_words=None, rec_words=None,
                    pool=None, times=None, time_scale=1e-3, rows=None,
                    info=None, item_features=None, rec_extra=None,
                    subject=None, counters=None):
    """
    Turns a standard struct into trials.

    d : mat_struct with at least `recalls` (and `intrusions`, `rec_itemnos`
        where present)
    pres_nos : (T, L) item numbers of the presented items, or None
    pres_words : (T, L) words of the presented items, or None.  The item is
        the word if there is one, else the pool word of the item number, else
        the item number as a string.
    rec_words : (T, R) words of the responses (used for intrusions), or None
    pool : list of words (index 0 = item number 1), or None
    times : (T, R) recall times, multiplied by time_scale to give seconds
    rows : indices of the rows to convert (default all)
    info : dict name -> (T,) array of list-level values
    item_features : dict name -> (T, L) array of per-item values
    rec_extra : dict name -> (function(row, column) -> value) for extra keys of
        recalled items
    counters : dict that receives counts of oddities
    """
    recalls = np.asarray(d.recalls)
    n_trials = recalls.shape[0]
    intr = np.asarray(d.intrusions) if hasattr(d, 'intrusions') else None
    rec_nos = np.asarray(d.rec_itemnos) if hasattr(d, 'rec_itemnos') else None
    subject = np.asarray(d.subject if subject is None else subject)
    counters = {} if counters is None else counters
    info = info or {}
    item_features = item_features or {}
    rec_extra = rec_extra or {}
    n_pos = (pres_nos if pres_nos is not None else pres_words).shape[1]

    def name(no, word=None):
        if word is not None:
            return word
        if pool is not None:
            return pool[no - 1]
        return str(no)

    trials = []
    for i in (range(n_trials) if rows is None else rows):
        row = recalls[i]
        used = np.flatnonzero(row != 0)
        n_resp = int(used[-1]) + 1 if len(used) else 0
        if (row[:n_resp] == 0).any():
            raise ValueError('row %d: padding inside the response sequence' % i)

        pres = []
        for j in range(n_pos):
            no = int(pres_nos[i, j]) if pres_nos is not None else None
            word = _text(pres_words[i, j]) if pres_words is not None else None
            item = {'item': name(no, word)}
            if no is not None and (word is not None or pool is not None):
                item['itemno'] = no
            for key, arr in item_features.items():
                item[key] = arr[i, j]
            pres.append(item)
        items_here = [p['item'] for p in pres]

        resp = []
        for j in range(n_resp):
            code = int(row[j])
            t = NAN if times is None else float(times[i, j]) * time_scale
            extra = {k: f(i, j) for k, f in rec_extra.items()}
            no = _int(rec_nos[i, j]) if rec_nos is not None else None
            word = _text(rec_words[i, j]) if rec_words is not None else None
            if code > 0:
                if no is not None and pres_nos is not None and no != int(pres_nos[i, code - 1]):
                    counters['position_item_disagree'] = counters.get('position_item_disagree', 0) + 1
                resp.append(response(pos=code, time=t, extra=extra))
            elif code in REPEAT_CODES:
                # repeat of an item of this list: find its position by item number
                where = np.flatnonzero(np.asarray(pres_nos[i]) == no)
                if len(where) != 1:
                    raise ValueError('row %d: repeat code without a list item' % i)
                resp.append(response(pos=int(where[0]) + 1, time=t, extra=extra))
            elif code == -1:
                kind_code = int(intr[i, j]) if intr is not None else None
                if kind_code is None or kind_code == 0:
                    kind, lag = 'intrusion', None
                elif kind_code > 0:
                    kind, lag = 'prior-list', kind_code
                elif kind_code == -1:
                    kind, lag = 'extra-list', None
                else:
                    kind, lag = 'intrusion', None
                    counters['undocumented_intrusion_code'] = counters.get('undocumented_intrusion_code', 0) + 1
                feats = {}
                if word is not None:
                    item = word
                elif no is not None and no > 0:
                    item = name(no)
                else:
                    item = None
                if no is not None and no > 0 and 'itemno' in pres[0]:
                    feats['itemno'] = no
                if item is not None and item in items_here:
                    # the file codes the response as an intrusion although its
                    # word is on the list: keep the file's coding
                    counters.setdefault('intrusion_word_on_list', []).append(
                        'subject %s, row %d of the file, response %d: %s'
                        % (subject[i], i + 1, j + 1, item))
                    item = None
                resp.append(response(item=item, kind=kind, lag=lag, time=t,
                                     extra=extra, feats=feats))
            else:
                raise ValueError('row %d: unknown recall code %d' % (i, code))

        trials.append(dict(subject=subject[i].item() if hasattr(subject[i], 'item') else subject[i],
                           info={k: v[i] for k, v in info.items()},
                           pres=pres, resp=resp, raw=row[:n_resp].tolist(),
                           n_pos=n_pos))
    return trials


def _note_counters(notes, counters, n_what):
    if counters.get('intrusion_word_on_list'):
        notes.append('%d response(s) are coded as intrusions in `recalls` although the word given '
                     'for them is an item of the same list. The coding of the file is kept: they '
                     "are stored as intrusions with the item '<intrusion>' (otherwise quail would "
                     'match them to the list item). They are: %s.'
                     % (len(counters['intrusion_word_on_list']),
                        '; '.join(counters['intrusion_word_on_list'])))
    if counters.get('position_item_disagree'):
        notes.append('%d correct recalls have a rec_itemnos value that differs from the '
                     'presented item number at the recalled serial position; the serial '
                     'position in `recalls` was used.' % counters['position_item_disagree'])


# PEERS-based archives ---------------------------------------------------------

def peers_pool(raw):
    """The 1638-word PEERS pool (ltpFR_wp.txt), shipped in HealEtal14"""
    return read_pool(os.path.join(raw, 'HealEtal14', 'HealEtal14.data', 'ltpFR_wp.txt'))


LISTTYPE = {-1: 'no task', 0: 'size', 1: 'animacy', 2: 'task shift'}


def healkaha14(raw):
    d = load(os.path.join(raw, 'HealKaha14', 'HealKaha14.data', 'HealKaha13.mat'))
    c = {}
    listtype = np.array([LISTTYPE[int(x)] for x in d.listtype], dtype=object)
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), pres_words=np.asarray(d.pres_items),
        rec_words=np.asarray(d.rec_items),
        info=dict(session=np.asarray(d.session), listtype=listtype), counters=c)
    notes = ['Free-recall lists of PEERS sessions 1-7 (16 lists per session), file HealKaha13.mat.',
             "Feature 'listtype' is the encoding task of the list (README: -1 = no task, 0 = size, "
             "1 = animacy, 2 = task shift), given here as 'no task', 'size', 'animacy', 'task shift'. "
             'The task of each item of a task-shift list is not in the file.',
             'No recall times in this file.',
             'subjects.txt lists 125 subjects; the struct has 126.']
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['session', 'listtype'], notes=notes, items='words')


def healetal14(raw):
    d = load(os.path.join(raw, 'HealEtal14', 'HealEtal14.data', 'HealEtal14.mat'))
    c = {}
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), pres_words=np.asarray(d.pres_items),
        rec_words=np.asarray(d.rec_items), times=np.asarray(d.times),
        info=dict(session=np.asarray(d.session)), counters=c)
    notes = ['Free-recall lists of PEERS sessions 1-14; subjects have 112 to 198 lists (lists '
             'missing at the end of the egg rows are padding).',
             'The README describes a `listtype` field (encoding task) that is not in the file, so '
             'task and distractor conditions are not coded.',
             'The file also holds `fsiq` (IQ of the 141 subjects, 40 NaN), stored in meta["fsiq"] '
             'in the order of meta["subjects"] (the order of the unique sorted subject numbers).',
             'Recall times: ms from recall onset in the file, seconds here; 8 negative times '
             '(min -0.098 s) are kept as they are.']
    _note_counters(notes, c, 'recalls')
    subjects = sorted({t['subject'] for t in trials})
    fsiq = np.asarray(loadmat(os.path.join(raw, 'HealEtal14', 'HealEtal14.data', 'HealEtal14.mat'),
                              squeeze_me=True, variable_names=['fsiq'])['fsiq'], float)
    by = dict(zip(subjects, fsiq.tolist()))
    order = list(dict.fromkeys(t['subject'] for t in trials))
    return dict(trials=trials, list_features=['session'], notes=notes, items='words',
                meta_extra={'fsiq': [None if np.isnan(by[s]) else by[s] for s in order]})


def _healkaha15(raw, fname, who):
    d = load(os.path.join(raw, 'HealKaha15', 'HealKaha15.data', fname))
    c = {}
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_indices), pool=peers_pool(raw),
        times=np.asarray(d.times), info=dict(session=np.asarray(d.session)), counters=c)
    notes = ['PEERS %s adults, 24 lists per subject (sessions 2-7, 4 lists per session), file %s.' % (who, fname),
             'Presented items are in the field `pres_indices` (the README calls it `pres_itemnos`); '
             'the README describes a `listtype` field that is not in the file.',
             'Words were looked up in the 1638-word PEERS pool ltpFR_wp.txt, which is shipped in the '
             'HealEtal14 archive, not in this one (item number = line number, 1-based). Out-of-pool '
             "intrusions have no word in this file and are '<intrusion>'.",
             'Recall times: ms from recall onset in the file, seconds here; negative times are kept.']
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['session'], notes=notes, items='words')


def healkaha15_young(raw):
    return _healkaha15(raw, 'PEERS_younger_adults.mat', 'younger')


def healkaha15_older(raw):
    return _healkaha15(raw, 'PEERS_older_adults.mat', 'older')


def _lohnas(raw, var):
    d = load(os.path.join(raw, 'LohnEtal15', 'LohnEtal14.data', 'L13_data.mat'), var)
    c = {}
    rec_extra = {}
    if var == 'data_efr':
        rejected = np.asarray(d.rejected)
        rec_extra['rejected'] = lambda i, j: bool(rejected[i, j] == 1)
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), pool=peers_pool(raw),
        info=dict(session=np.asarray(d.session)), rec_extra=rec_extra, counters=c)
    notes = ['PEERS data as used by Lohnas et al. (2015), struct `%s` of L13_data.mat.' % var,
             'Words were looked up in the 1638-word PEERS pool ltpFR_wp.txt, which is shipped in the '
             'HealEtal14 archive, not in this one. Out-of-pool intrusions are \'<intrusion>\'.',
             'No recall times in this file.']
    if var == 'data_efr':
        notes.append("Externalized free recall: every recalled item has the key 'rejected' (True = "
                     'the participant rejected the response as an error; in the file 1 = rejected, '
                     'NaN = not rejected). Rejected responses are kept in the recall sequence, so '
                     "quail's analyses count a rejected correct item as recalled unless you filter on "
                     "'rejected'.")
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['session'], notes=notes, items='words')


def lohnas_ifr(raw):
    return _lohnas(raw, 'data_ifr')


def lohnas_efr(raw):
    return _lohnas(raw, 'data_efr')


# other struct archives --------------------------------------------------------

def miller(raw):
    d = load(os.path.join(raw, 'MillEtal12a', 'MillEtal12a.mat'))
    c = {}
    p = d.pres
    if not (np.asarray(p.itemno) == np.asarray(d.pres_itemnos)).all():
        raise ValueError('MillEtal12a: data.pres is not aligned with data.pres_itemnos')
    feats = dict(store=np.asarray(p.store), storeno=np.asarray(d.pres_storeno),
                 store_x=np.asarray(p.storeX), store_y=np.asarray(p.storeY),
                 pres_x=np.asarray(p.presX), pres_y=np.asarray(p.presY))
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), pres_words=np.asarray(d.pres_items),
        rec_words=np.asarray(d.rec_items), times=np.asarray(d.times),
        info=dict(session=np.asarray(d.session), subjid=np.asarray(d.subjid)),
        item_features=feats, counters=c)
    notes = ['Items are objects delivered to stores in a virtual town. Item features: store (name), '
             'storeno, store_x/store_y (location of the store), pres_x/pres_y (where the participant '
             'was when the item was presented), from data.pres.',
             'README says session is "either 2 or 3"; the file has sessions 0-3.',
             'README describes pres_itemnos as "the presented word, in text"; the text is in pres_items.',
             'Final free recall (data.ffr) and store recall (data.sr) are not converted.',
             '10 intrusions have NaN in rec_itemnos and no word: they are \'<intrusion>\'.',
             'One subject has 5 lists, the others 29.']
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['session'], notes=notes, items='words')


TASK = {0: 'size', 1: 'animacy'}
LISTTYPE09 = {0: 'size', 1: 'animacy', 2: 'task shift'}


def polyn2009a(raw):
    base = os.path.join(raw, 'PolyEtal09', 'PolyEtal09_PsyRev')
    D = load(os.path.join(base, 'PolyEtal09_data.mat'))
    pool = [str(w) for w in loadmat(os.path.join(base, 'LSA_tfr.mat'), squeeze_me=True,
                                    variable_names=['tfr_wp'])['tfr_wp']]
    d = D.full
    key = lambda s, i: (int(s.subject[i]), int(s.session[i]),
                        tuple(np.asarray(s.pres_itemnos)[i].tolist()))
    analyzed = {key(s, i) for s in (D.co, D.sh) for i in range(len(s.subject))}
    in_set = np.array([key(d, i) in analyzed for i in range(len(d.subject))])
    c = {}
    task = np.array([[TASK[int(x)] for x in row] for row in np.asarray(d.pres_task)], dtype=object)
    react = np.asarray(d.react_time).astype(float) / 1000.0
    listtype = np.array([LISTTYPE09[int(x)] for x in d.listType], dtype=object)
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), pool=pool, times=np.asarray(d.times),
        info=dict(session=np.asarray(d.session), listtype=listtype,
                  in_control_or_shift_set=in_set),
        item_features=dict(task=task, task_rt=react), counters=c)
    notes = ['Converted from data.full ("all conditions, including practice trials"): 1,394 lists.',
             'The file does not flag practice lists. meta["lists"][subject][list]'
             '["in_control_or_shift_set"] is True for the 1,262 lists that also occur in data.co '
             '(control) or data.sh (task shift), matched on subject, session and presented items; '
             'the other 132 lists are presumably the practice lists (not stated in the README).',
             "Item features: task ('size' or 'animacy', from pres_task 0/1), task_rt (time to make "
             'the task response, s; the file has 2 negative values, kept), listtype (README: 0 = '
             'size, 1 = animacy, 2 = task shift).',
             'Repeats are coded -2 in `recalls`; they are stored as repeated recalls of the item '
             'that rec_itemnos names.',
             'Words from tfr_wp in LSA_tfr.mat (1297 words; item number = 1-based index).',
             'Recall times: ms from recall onset in the file, seconds here.']
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['session', 'listtype'], notes=notes, items='words')


def polyn2009b(raw):
    D = load(os.path.join(raw, 'PolyEtalTulv', 'esw_data.mat'))
    d = D.full
    c = {}
    task = np.array([[TASK[int(x)] for x in row] for row in np.asarray(d.pres_task)], dtype=object)
    listtype = np.array([LISTTYPE09[int(x)] for x in d.listType], dtype=object)
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), times=np.asarray(d.times),
        info=dict(listtype=listtype), item_features=dict(task=task), counters=c)
    notes = ['The archive is a single undocumented file (esw_data.mat, no README, no word pool). '
             'Field meanings, the task/listtype codes (0 = size, 1 = animacy, 2 = task shift) and the '
             'unit of the recall times (ms) are taken from the README of PolyEtal09, which has the '
             'same field names; that this file is the data of Polyn, Norman & Kahana (2009b) rests '
             'on the archive name only.',
             'Items are item numbers (1..218) as strings: the word pool is not in the archive.',
             'Converted from data.full (288 lists); data.co, data.sh and data.fake are not converted.',
             'Repeats are coded -2; stored as repeated recalls of the item that rec_itemnos names.',
             "All intrusions are coded extra-list with no item number ('<intrusion>'); prior-list "
             'intrusions are not distinguished in the file.',
             'The recall arrays are only 12 wide (= list length), so longer response sequences, if '
             'any, were truncated in the source.']
    return dict(trials=trials, list_features=['listtype'], notes=notes, items='codes')


def _polyn2011(raw, cued):
    d = load(os.path.join(raw, 'PolyEtal11', 'PolyEtal11_JEPLMC', 'PolyEtal11_JEPLMC_data.mat'))
    rec_task = np.asarray(d.rec_task)
    rows = np.flatnonzero(rec_task == 3 if cued else rec_task != 3)
    names = {1: 'uncategorized list, free recall', 2: 'categorized list, free recall',
             3: 'categorized list, recall by category'}
    c = {}
    rec_extra = {}
    info = dict(session=np.asarray(d.session), trial=np.asarray(d.trial),
                rec_task=np.array([names[int(x)] for x in rec_task], dtype=object))
    if cued:
        period = np.asarray(d.rec_period)
        rec_extra['rec_period'] = lambda i, j: int(period[i, j])
        cats = np.asarray(d.task_cat)
        info['cue_categories'] = np.array([' | '.join(str(x) for x in row) for row in cats], dtype=object)
    trials = standard_trials(
        d, pres_words=np.asarray(d.pres_items), rec_words=np.asarray(d.rec_items),
        times=np.asarray(d.times), rows=rows, info=info,
        item_features=dict(category=np.asarray(d.pres_cat)), rec_extra=rec_extra, counters=c)
    # category of intrusions, where the file gives one
    rec_cat = np.asarray(d.rec_cat)
    for t, i in zip(trials, rows):
        for j, r in enumerate(t['resp']):
            if r['pos'] is None:
                cat = rec_cat[i, j]
                r['feats']['category'] = str(cat) if isinstance(cat, str) and cat else None
    notes = ['README: rec_task "1 = uncategorized list, free recall 2 = categorized list, free recall '
             '3 = categorized list, recall-by-category". The lists of rec_task 1 and 2 (free recall) '
             'and of rec_task 3 (recall by category) are read separately.',
             "Item feature 'category' is the category of each word (pres_cat); for intrusions it is "
             'rec_cat where the file gives one.',
             'Recall times: ms from recall-period onset in the file, seconds here.',
             'README: "a handful of subjects have fewer trials than others. This is due to a minor '
             'coding error that affected 11 trials from the experiment. We have excluded these trials '
             'from the data structure."',
             'README mentions tfr_wp and sem_mat, which are not in the archive.']
    if cued:
        notes.append('Recall by category: the three category-cued recall periods of a list are '
                     "concatenated in one recall sequence; the key 'rec_period' (1-3) of each recalled "
                     'item says which period it belongs to, and the recall times restart at each '
                     'period (they are seconds from the start of that period, so they are not '
                     'non-decreasing over the whole sequence). meta["lists"][..]["cue_categories"] '
                     'gives the cue categories in the order of the file (task_cat).')
    return dict(trials=trials, list_features=['session', 'rec_task'], notes=notes, items='words')


def polyn2011_fr(raw):
    return _polyn2011(raw, cued=False)


def polyn2011_cued(raw):
    return _polyn2011(raw, cued=True)


def klein(raw):
    d = load(os.path.join(raw, 'KleiEtal05', 'KleiEtal05', 'KleiEtal05.mat'))
    cond = {0: 'FR-V', 1: 'FR-C', 2: 'SR'}
    c = {}
    # each list is studied and recalled on 5 successive rows with the same `trial` value
    subject, trial = np.asarray(d.subject), np.asarray(d.trial)
    attempt = np.zeros(len(trial), int)
    seen = {}
    for i in range(len(trial)):
        k = (int(subject[i]), int(trial[i]))
        seen[k] = seen.get(k, 0) + 1
        attempt[i] = seen[k]
    if set(seen.values()) != {5}:
        raise ValueError('KleiEtal05: expected 5 rows per (subject, trial)')
    trials = standard_trials(
        d, pres_nos=np.asarray(d.pres_itemnos), times=np.asarray(d.times),
        info=dict(condition=np.array([cond[int(x)] for x in d.cond], dtype=object),
                  list_number=trial, attempt=attempt), counters=c)
    notes = ['README: "The .cond field of the .mat file indicates the condition: 0 = FR-V, 1 = FR-C, '
             '2 = SR." All three conditions (105 rows each per subject) are in this one egg, in file '
             "order; the feature 'condition' and meta['lists'] say which is which. SR is serial "
             'recall, not free recall: select lists by condition before analyzing.',
             "Multi-trial data: every list occupies 5 successive rows with the same value of the "
             "file's `trial` field (feature 'list_number'); 'attempt' (1-5) is the position of the "
             'row among them, derived from row order (the file has no such field). The same words '
             'therefore recur across rows.',
             'Prior-list intrusions are all coded 1 in `intrusions` regardless of how many lists '
             'back; intrusion_lag is 1 for all of them and should not be read as a lag.',
             'Items are item numbers (1..1474) as strings: no word pool for them was identified in '
             'the archive.',
             'README: subjects 14, 17, 27, 900, 901, 902 and the practice lists were excluded when '
             'the .mat file was made; the raw subject_data files are not converted.',
             'Recall times: presumably ms from recall onset (not documented), seconds here; 3 '
             'negative values are kept.']
    _note_counters(notes, c, 'recalls')
    return dict(trials=trials, list_features=['condition', 'list_number', 'attempt'],
                notes=notes, items='codes')
