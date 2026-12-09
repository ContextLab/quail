"""Penn "5-line text block" files -> trials (see common.py).

A trial is a block of tab-separated lines; blocks are separated by a blank
line:

    1  header (subject, session, trial, condition)
    2  the presented items (pool indices or words)
    3  the serial position of each response; negative values are intrusions
    4  the item (pool index or word) of each response
    5  the time of each response in ms (inter-response times in most files)

Zaromb et al. (2006) use a 7-line variant with a fixed 8-line stride
(parse_stride).
"""


def split_fields(line):
    """Tab-separated fields of a line; the files end most lines with a tab"""
    line = line.rstrip('\r\n')
    fields = line.split('\t')
    if fields and fields[-1] == '':
        fields = fields[:-1]
    return [f.strip() for f in fields]


def parse_blocks(text, n_lines=5):
    """
    Splits the text of a blank-line separated file into blocks of n_lines
    lists of fields.

    A trial that is broken in two by a stray blank line (four trials of
    HowaKaha99 Delay.dat) is put together again: consecutive short runs of
    non-blank lines are joined when together they have exactly n_lines
    lines.  Anything else raises ValueError.

    Returns (blocks, n_joined).
    """
    runs, cur = [], []
    for line in text.split('\n'):
        if line.strip() == '':
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(split_fields(line))
    if cur:
        runs.append(cur)

    blocks, pending, n_joined = [], [], 0
    for run in runs:
        if not pending and len(run) == n_lines:
            blocks.append(run)
            continue
        pending = pending + run
        if len(pending) == n_lines:
            blocks.append(pending)
            pending = []
            n_joined += 1
        elif len(pending) > n_lines:
            raise ValueError('cannot split the file into blocks of %d lines near %r'
                             % (n_lines, pending[0]))
    if pending:
        raise ValueError('incomplete block at the end of the file: %r' % (pending[0],))
    return blocks, n_joined


def parse_stride(text, n_lines=7):
    """
    Splits a file with a fixed stride of n_lines data lines + 1 blank line
    (ZaroEtal06: a trial without recalls has EMPTY lines 4-7, so blank lines
    cannot be used as separators).  Returns a list of blocks.
    """
    lines = text.split('\n')
    # the blank lines at the end of the file may belong to a last trial
    # without recalls: drop them, then fill the last block up again
    while lines and lines[-1].strip() == '':
        lines.pop()
    if len(lines) % (n_lines + 1) >= 3:
        lines += [''] * (n_lines + 1 - len(lines) % (n_lines + 1))
    blocks = []
    for start in range(0, len(lines), n_lines + 1):
        chunk = lines[start:start + n_lines + 1]
        if len(chunk) < n_lines:
            raise ValueError('incomplete block at line %d' % (start + 1))
        if len(chunk) > n_lines and chunk[n_lines].strip() != '':
            raise ValueError('line %d should be blank' % (start + n_lines + 1))
        blocks.append([split_fields(l) for l in chunk[:n_lines]])
    return blocks


def ints(fields):
    """Fields of a numeric line -> ints.  A few fields of the files hold two
    numbers separated by a space instead of a tab (e.g. '-100 -500'); they
    are split."""
    return [int(x) for f in fields for x in f.split()]


def floats(fields):
    return [float(x) for f in fields for x in f.split()]


def decode_position(code, style):
    """
    Decodes a serial-position code of line 3.

    style 'lag_pos'  : -(100 * lag + position), e.g. -104 = 1 list back,
                       position 4; -4703 = 47 lists back, position 3
    style 'lag_only' : -(100 * lag), e.g. -200 = 2 lists back (HowaKaha99 Exp. 1)

    Returns (kind, position, lag, prior_position):
      ('correct', position, None, None) for a positive code,
      ('extra-list', None, None, None) for -99,
      ('prior-list', None, lag, prior_position or None) otherwise.
    Raises ValueError for a code that does not fit the style.
    """
    if code > 0:
        return 'correct', code, None, None
    if code == -99:
        return 'extra-list', None, None, None
    if code > -100:
        raise ValueError('unknown serial position code %d' % code)
    lag, pos = divmod(-code, 100)
    if style == 'lag_only':
        if pos != 0:
            raise ValueError('code %d is not -(100 x lag)' % code)
        return 'prior-list', None, lag, None
    if style == 'lag_pos':
        if pos == 0:
            raise ValueError('code %d has no serial position' % code)
        return 'prior-list', None, lag, pos
    raise ValueError('unknown style %r' % style)


def cumulative_seconds(irts_ms):
    """Inter-response times in ms -> times from the start of recall in s"""
    out, total = [], 0.0
    for x in irts_ms:
        total += float(x)
        out.append(total / 1000.0)
    return out


# trials ----------------------------------------------------------------------

import os  # noqa: E402

import common  # noqa: E402
from common import response  # noqa: E402


def read(path):
    with open(path, encoding='latin-1') as f:
        return f.read()


def five_line_trials(blocks, *, style, pres_name, resp_name, info, words=False,
                     counters=None):
    """
    Blocks of a 5-line file -> trials.

    style : how prior-list intrusions are coded (see decode_position)
    pres_name : function(field of line 2) -> item name
    resp_name : function(field of line 4) -> item name of an intrusion, or
        None if the field does not name an item
    info : function(header ints) -> (subject, dict of list-level values)
    words : True if lines 2 and 4 hold words rather than item numbers
    counters : dict that receives counts of oddities

    Recall times: line 5 holds inter-response times in ms; they are summed to
    give seconds from the start of the recall period.
    """
    counters = {} if counters is None else counters
    trials = []
    for b in blocks:
        header = ints(b[0])
        subject, list_info = info(header)
        pres_fields = b[1] if words else [str(x) for x in ints(b[1])]
        codes = ints(b[2])
        items = b[3] if words else [str(x) for x in ints(b[3])]
        times = cumulative_seconds(floats(b[4]))
        if not (len(codes) == len(items) == len(times)):
            raise ValueError('trial %r: lines 3-5 have %d, %d and %d fields'
                             % (b[0], len(codes), len(items), len(times)))
        pres = []
        for f in pres_fields:
            d = {'item': pres_name(f)}
            if not words:
                d['itemno'] = int(f)
            pres.append(d)
        names_here = [p['item'] for p in pres]
        resp = []
        for code, field, t in zip(codes, items, times):
            extra = {'response_code': field if words else int(field)}
            try:
                kind, pos, lag, prior_pos = decode_position(code, style)
            except ValueError:
                counters.setdefault('undecodable', []).append(
                    'subject %s, header %s: code %d' % (subject, ' '.join(b[0]), code))
                kind, pos, lag, prior_pos = 'intrusion', None, None, None
            if kind == 'correct':
                if pos > len(pres):
                    raise ValueError('trial %r: position %d' % (b[0], pos))
                resp.append(response(pos=pos, time=t, extra=extra))
                continue
            name = resp_name(field)
            if name is not None and name in names_here:
                counters.setdefault('intrusion_on_list', []).append(
                    'subject %s, header %s: code %d, item %s'
                    % (subject, ' '.join(b[0]), code, field))
                name = None
            extra['prior_position'] = prior_pos
            resp.append(response(item=name, kind=kind, lag=lag, time=t, extra=extra))
        trials.append(dict(subject=subject, info=list_info, pres=pres, resp=resp,
                           raw=codes, n_pos=len(pres)))
    return trials


def _odd_notes(notes, counters):
    if counters.get('undecodable'):
        notes.append('%d response(s) have a serial-position code that fits neither the README nor '
                     "the coding seen in the rest of the file; they are stored as recall_type "
                     "'intrusion' (kind unknown): %s."
                     % (len(counters['undecodable']), '; '.join(counters['undecodable'])))
    if counters.get('intrusion_on_list'):
        cases = counters['intrusion_on_list']
        shown = '; '.join(cases[:12]) + ('; ...' if len(cases) > 12 else '')
        notes.append('%d response(s) are coded as intrusions on line 3 although the item given for '
                     'them on line 4 is an item of the same list. The coding of line 3 is kept: they '
                     "are stored as intrusions with the item '<intrusion>' (otherwise quail would "
                     "match them to the list item); the item given is in 'response_code'. Cases "
                     '(header = subject session trial condition): %s.' % (len(cases), shown))


COMMON_NOTES = [
    "Every recalled item has 'response_code': the field of line 4 of the trial (the item the file "
    "gives for the response), untouched; prior-list intrusions also have 'prior_position' where "
    'the code gives the serial position on the earlier list.',
    'Line 5 of a trial holds inter-response times in ms; rec_onsets are their running sum in '
    'seconds, i.e. seconds from the start of the recall period assuming the first time is '
    'measured from the start of recall.',
    'Every trial in the file has at least one response; whether lists without any recall were '
    'left out of the file is not documented.',
]


# Howard & Kahana (1999) --------------------------------------------------------

def _howard_pool(raw):
    with open(os.path.join(raw, 'HowaKaha99', 'HowaKaha99', 'ltr-nounpool.txt'), encoding='latin-1') as f:
        return [l.strip() for l in f if l.strip()]


def _howard_names(pool):
    def pres_name(f):
        return pool[int(f) - 1]

    def resp_name(f):
        n = int(f)
        return pool[n - 1] if 1 <= n <= 480 else None      # 481 = ZZINTRUSION
    return pres_name, resp_name


# (subject, trial) of Exp. 1 left out of both files (see _howard_exp1)
EXP1_EXCLUDED = {(109, 18)}


def _howard_exp1(raw, fname, label):
    pool = _howard_pool(raw)
    blocks, n_joined = parse_blocks(read(os.path.join(raw, 'HowaKaha99', 'HowaKaha99', fname)))
    pres_name, resp_name = _howard_names(pool)
    c = {}
    trials = five_line_trials(
        blocks, style='lag_only', pres_name=pres_name, resp_name=resp_name,
        info=lambda h: (h[0], dict(session=h[1], trial=h[2], condition=label)), counters=c)
    # subject 109, trial 18 is in both Immed.dat and Delay.dat with the same list and the
    # same responses, so its condition is unknown: both copies are left out
    n_before = len(trials)
    trials = [t for t in trials if (t['subject'], t['info']['trial']) not in EXP1_EXCLUDED]
    n_excluded = n_before - len(trials)
    if n_excluded != 1:
        raise ValueError('%s: expected to leave out 1 trial (subject 109, trial 18), found %d'
                         % (fname, n_excluded))
    # the lists of a subject in the order in which they were run
    first = {}
    for i, t in enumerate(trials):
        first.setdefault(t['subject'], i)
    trials.sort(key=lambda t: (first[t['subject']], t['info']['session'], t['info']['trial']))
    notes = ['Experiment 1, %s free recall (%s). The same 62 subjects are in Immed.dat and '
             'Delay.dat. meta["lists"][..]["trial"] is the third header field (trial number in the '
             'session); it is not in increasing order in the file, so the lists are ordered by it. '
             'Practice trials 1-2 are absent from the archive (trial numbers start at 3).'
             % (label, fname),
             'Subject 109, trial 18 was left out: it appears in both Immed.dat and Delay.dat with '
             'the identical list and responses, so its condition is unknown (both copies left out; '
             'no other trial was dropped).',
             'README gives the header as "Subject trial cumulative_trial" for Experiment 1; the files '
             'have 4 fields: subject, 1, trial, condition (0 in Immed.dat, 1 in Delay.dat).',
             'README: "A serial position of -n (Experiment 1) means that the response was presented n '
             'lists prior". In the files prior-list intrusions are -100, -200, ... (= -100 x lists '
             'back, no serial position) and their item index is 481 (= ZZINTRUSION), so the intruded '
             "word is unknown ('<intrusion>') and only intrusion_lag is known. The lag counts lists "
             'of the whole session, which mixed both conditions.',
             'Extra-list intrusions (-99) also carry item index 481: word unknown.',
             'Words from ltr-nounpool.txt (item index = line number, 1-based).']
    if n_joined:
        notes.append('%d trial(s) are split by a stray blank line in the file and were put together '
                     'again.' % n_joined)
    notes += COMMON_NOTES
    _odd_notes(notes, c)
    return dict(trials=trials, list_features=['condition'], notes=notes, items='words')


def howard1999_exp1_immediate(raw):
    return _howard_exp1(raw, 'Immed.dat', 'immediate')


def howard1999_exp1_delayed(raw):
    return _howard_exp1(raw, 'Delay.dat', 'delayed')


def howard1999_exp2(raw):
    pool = _howard_pool(raw)
    pres_name, resp_name = _howard_names(pool)
    ipi = {0: 0, 1: 2, 2: 8, 3: 16}
    c = {}
    trials = []
    for k in range(4):
        blocks, n_joined = parse_blocks(read(os.path.join(raw, 'HowaKaha99', 'HowaKaha99', 'Ltr%d.dat' % k)))
        if n_joined:
            raise ValueError('unexpected broken trials in Ltr%d.dat' % k)
        got = five_line_trials(
            blocks, style='lag_pos', pres_name=pres_name, resp_name=resp_name,
            info=lambda h: (h[0], dict(session=h[1], trial=h[2], ipi_s=ipi[h[3]])), counters=c)
        if any(t['info']['ipi_s'] != ipi[k] for t in got):
            raise ValueError('Ltr%d.dat: condition field does not match the file' % k)
        trials += got
    # the four files are the four conditions of the same sessions: put the
    # lists of a subject back in the order in which they were run
    first = {}
    for i, t in enumerate(trials):
        first.setdefault(t['subject'], i)
    trials.sort(key=lambda t: (first[t['subject']], t['info']['session'], t['info']['trial']))
    keys = [(t['subject'], t['info']['session'], t['info']['trial']) for t in trials]
    if len(keys) != len(set(keys)):
        raise ValueError('HowaKaha99 Exp. 2: (subject, session, trial) is not unique')
    # check the prior-list codes against the lists they point to
    index = {k: t for k, t in zip(keys, trials)}
    n_pli = n_ok = 0
    for t in trials:
        for r in t['resp']:
            if r['kind'] == 'prior-list':
                n_pli += 1
                src = index.get((t['subject'], t['info']['session'], t['info']['trial'] - r['lag']))
                if src is not None and src['pres'][r['extra']['prior_position'] - 1]['item'] == r['item']:
                    n_ok += 1
    notes = ['Experiment 2, continuous-distractor free recall. Ltr0.dat-Ltr3.dat are the four '
             'inter-presentation-interval conditions (README: "IPI conditions 0, 2, 8 and 16 s '
             'respectively"), run within subject and session. The four files are merged into one egg '
             "and each subject's lists are ordered by session and trial number (header fields 2 and "
             "3); the feature 'ipi_s' gives the condition of each list.",
             'Prior-list intrusions are coded -(100 x lists back + serial position); %d of %d point '
             'to a list of the merged data on which the item of line 4 was presented at that '
             'position.' % (n_ok, n_pli),
             'Extra-list intrusions (-99) carry item index 481 (= ZZINTRUSION, word unknown) or a '
             'real pool index (word known).',
             'Words from ltr-nounpool.txt (item index = line number, 1-based).']
    notes += COMMON_NOTES
    _odd_notes(notes, c)
    return dict(trials=trials, list_features=['session', 'ipi_s'], notes=notes, items='words')


# Kahana, Howard, Zaromb & Wingfield (2002) ---------------------------------------

def _kahana2002(raw, exp, group):
    fname = 'KahaWingJEP.exp%d%s.dat' % (exp, {'young': 'yng', 'older': 'old'}[group])
    blocks, n_joined = parse_blocks(read(os.path.join(raw, 'KahaEtal02', 'KahaEtal02', fname)))
    if n_joined:
        raise ValueError('unexpected broken trials in ' + fname)
    shift = 1 if exp == 2 else 0     # exp 2: line 4 codes = line 2 codes - 1

    def resp_name(f):
        n = int(f)
        return str(n + shift) if n > 0 else None           # 0 = no pool item

    c = {}
    trials = five_line_trials(
        blocks, style='lag_pos', pres_name=str, resp_name=resp_name,
        info=lambda h: (h[0], dict(session=h[1], trial=h[2], group=group)), counters=c)
    # check the two code bases against each other and the prior-list codes
    index = {(t['subject'], t['info']['trial']): t for t in trials}
    n_cor = n_cor_ok = n_pli = n_pli_ok = 0
    for t in trials:
        for r in t['resp']:
            if r['kind'] == 'correct':
                n_cor += 1
                n_cor_ok += r['extra']['response_code'] + shift == t['pres'][r['pos'] - 1]['itemno']
            elif r['kind'] == 'prior-list':
                n_pli += 1
                src = index.get((t['subject'], t['info']['trial'] - r['lag']))
                if src is not None and r['extra']['prior_position'] <= len(src['pres']):
                    n_pli_ok += src['pres'][r['extra']['prior_position'] - 1]['itemno'] == r['extra']['response_code'] + shift
    notes = ['Experiment %d (%s free recall), %s adults, file %s.'
             % (exp, 'immediate' if exp == 1 else 'delayed', group, fname),
             'README gives the header of Experiment 1 as "Subject trial cumulative_trial"; all four '
             'files have 4 fields: subject, session (always 1), trial, condition (0 = young file, '
             '1 = older file).',
             'README: "A serial position of -n (Experiment 1) means that the response was presented n '
             'lists prior". In the files of both experiments prior-list intrusions are coded '
             '-(100 x lists back + serial position).',
             'README: "A noun pool index of 481 is an extra-list intrusion". In the files the item '
             'code of a -99 response is 0 (stored as \'<intrusion>\') or an item code; 481 does not '
             'occur as such a marker.',
             'Items are item codes as strings, not words: KahaWingJEP.pool has 482 lines while the '
             'codes of line 2 run 1-480 in Experiment 1 and 2-481 in Experiment 2, and nothing in the '
             'archive says which line of the pool file a code refers to.',
             'Check of line 4 against line 2: %d of %d correct recalls and %d of %d prior-list '
             'intrusions carry the code of the item at the coded position%s.'
             % (n_cor_ok, n_cor, n_pli_ok, n_pli,
                ' plus 1' if shift == 0 else ' MINUS 1')]
    if exp == 2:
        notes.append('In the Experiment 2 files line 4 (responses) uses codes that are 1 lower than '
                     'line 2 (presented items) for every correct recall and prior-list intrusion '
                     '(e.g. presented 222 at position 9, recalled code 221). Items in the egg use the '
                     'codes of line 2; the item of an intrusion is its line-4 code + 1 (the raw '
                     "line-4 code is in 'response_code'). Whether the codes of Experiment 2 name the "
                     'same words as the codes of Experiment 1 is unknown.')
    else:
        notes[-1] = notes[-1].replace(' plus 1', '')
    notes.append('The HealKaha15 and LohnEtal15 archives hold struct versions of Experiment 1 with 30 '
                 'lists per subject; this file has 33 (one subject 19).' if exp == 1 else
                 'Two older subjects have 15 and 14 lists instead of 23.' if group == 'older' else
                 '25 subjects x 23 lists.')
    # responses coded -99 whose item is on the list: where are they?
    last_trial = max(t['info']['trial'] for t in trials)
    n_odd = n_last_pos = 0
    for t in trials:
        codes_here = [p['itemno'] for p in t['pres']]
        for r in t['resp']:
            if r['kind'] == 'extra-list' and r['extra']['response_code'] > 0 \
                    and r['extra']['response_code'] + shift in codes_here:
                n_odd += 1
                n_last_pos += (t['info']['trial'] == last_trial and
                               codes_here.index(r['extra']['response_code'] + shift) == len(codes_here) - 1)
    if n_odd:
        notes.append('Probable scoring error in the source file: %d responses are coded -99 '
                     '(extra-list intrusion) although their item is on the list; %d of them are a '
                     'recall of the item at the LAST serial position on the LAST trial of the subject '
                     '(trial %d). They are kept as the file codes them (see the note on responses '
                     'coded as intrusions below); recall of the last position on the last trial is '
                     'therefore undercounted.' % (n_odd, n_last_pos, last_trial))
    notes += COMMON_NOTES
    _odd_notes(notes, c)
    return dict(trials=trials, list_features=['group'], notes=notes, items='codes')


def kahana2002_exp1_young(raw):
    return _kahana2002(raw, 1, 'young')


def kahana2002_exp1_older(raw):
    return _kahana2002(raw, 1, 'older')


def kahana2002_exp2_young(raw):
    return _kahana2002(raw, 2, 'young')


def kahana2002_exp2_older(raw):
    return _kahana2002(raw, 2, 'older')


# Howard, Venkatadass, Norman & Kahana (2007) -------------------------------------

def howard2007(raw):
    blocks, n_joined = parse_blocks(read(os.path.join(raw, 'HowaEtal07', 'DAJM-data', 'DAJM.dat')))
    if n_joined:
        raise ValueError('unexpected broken trials in DAJM.dat')
    c = {}
    trials = five_line_trials(
        blocks, style='lag_pos', words=True, pres_name=str,
        resp_name=lambda f: None if f == '-99' else f,
        info=lambda h: (h[0], dict(session=h[1], trial=h[2], condition=h[3])), counters=c)
    index = {(t['subject'], t['info']['trial']): t for t in trials}
    n_pli = n_ok = n_missing = n_second = 0
    for t in trials:
        words = [p['item'] for p in t['pres']]
        for p in t['pres']:
            p['repeated'] = words.count(p['item']) > 1
        same = common.same_item_positions(words)
        if same:
            t['same_item'] = same
            firsts = [x for x in t['raw'] if x in same]
            n_second += sum(min(firsts.count(x), 1 + len(same[x])) - 1 for x in set(firsts))
        for r in t['resp']:
            if r['kind'] == 'prior-list':
                n_pli += 1
                src = index.get((t['subject'], t['info']['trial'] - r['lag']))
                if src is None:
                    n_missing += 1
                elif src['pres'][r['extra']['prior_position'] - 1]['item'] == r['item']:
                    n_ok += 1
    notes = ['One session per subject, 48 lists of 10 words (15 subjects have 47 lists, one has 16).',
             "The fourth header field is a condition number 0-4 whose meaning the README does not "
             "give; it is kept as the feature 'condition'. What the lists themselves show: in "
             'condition 0 the 10 words are different (12 lists excepted); in conditions 1-4 one word '
             'is presented twice, at serial positions 5 and 9 (condition 1), 5 and 10 (2), 6 and 9 '
             "(3), 6 and 10 (4), with a few exceptions. The item feature 'repeated' is True for a "
             'word that occurs twice on its list (derived from line 2, not a field of the file).',
             'A recall of a twice-presented word is coded in the file with the serial position of '
             "its FIRST presentation, also when the word is recalled a second time. quail's exact "
             'matching takes the first recall of such a word as a recall of its first presentation '
             'and a second recall as a recall of its second presentation (a third is a repeat of '
             'the first). In %d lists a twice-presented word is recalled more than once: these '
             'second recalls are repeats in the codes of the file and recalls of the second '
             "presentation in quail's analyses, which is how the egg was validated. quail's "
             'accuracy divides by 10 positions although such a list has 9 different words.'
             % n_second,
             'Prior-list intrusions are coded -(100 x lists back + serial position) (README); for %d '
             'of %d the word of line 4 is the word at that position of that list (%d point to a list '
             'that is not in the file). The word of line 4 is used as the item.'
             % (n_ok, n_pli, n_missing),
             "Extra-list intrusions (-99): line 4 gives the intruded word or '-99' (word unknown, "
             "'<intrusion>').",
             'The README calls line 5 "the reaction time in msec for the each recalled word"; the '
             'values decrease within the row in most trials, so they are treated as inter-response '
             'times.']
    notes += COMMON_NOTES
    _odd_notes(notes, c)
    return dict(trials=trials, list_features=['condition'], notes=notes, items='words')


# Zaromb et al. (2006): 7-line blocks ---------------------------------------------

def decode_zaromb_position(code):
    """
    Line 4 of a ZaroEtal06 trial -> (kind, position, lag).

    README: positions 1-20; "-10X" a prior-list intrusion from X lists back
    (in the files: -(100 + X), e.g. -101, -112); "-99" an extra-list
    intrusion; "-98" an extra-list intrusion that is a Toronto-noun-pool word.
    """
    if code > 0:
        return 'correct', code, None
    if code in (-99, -98):
        return 'extra-list', None, None
    if code < -100:
        return 'prior-list', None, -code - 100
    raise ValueError('unknown serial position code %d' % code)


def zaromb_trials(blocks, counters=None):
    counters = {} if counters is None else counters
    trials = []
    for b in blocks:
        header = ints(b[0])
        if len(header) != 5:
            raise ValueError('header %r' % (b[0],))
        subject, n_rec, session, trial, condition = header
        pres_codes, ages = ints(b[1]), ints(b[2])
        codes, items, history, times = ints(b[3]), ints(b[4]), ints(b[5]), floats(b[6])
        if not (len(codes) == len(items) == len(history) == len(times) == n_rec):
            raise ValueError('trial %r: lines 4-7 do not have %d fields' % (b[0], n_rec))
        if len(ages) != len(pres_codes) or len(set(pres_codes)) != len(pres_codes):
            raise ValueError('trial %r: bad presentation lines' % (b[0],))
        pres = []
        for code, age in zip(pres_codes, ages):
            pres.append({'item': str(code), 'itemno': code, 'age_code': age,
                         'lists_since_first_presentation': age // 10,
                         'recalled_on_first_presentation': None if age == 0 else bool(age % 10)})
            if age % 10 not in (0, 1):
                raise ValueError('trial %r: age code %d' % (b[0], age))
        resp = []
        for code, item, hist, t in zip(codes, items, history, times):
            kind, pos, lag = decode_zaromb_position(code)
            extra = {'response_code': item, 'history_code': hist}
            if kind == 'correct':
                if pres_codes[pos - 1] != item:
                    raise ValueError('trial %r: position %d is not item %d' % (b[0], pos, item))
                resp.append(response(pos=pos, time=t / 1000.0, extra=extra))
                continue
            name = None if item == -1 else str(item)
            if name is not None and item in pres_codes:
                raise ValueError('trial %r: intrusion %d is on the list' % (b[0], item))
            if kind == 'extra-list':
                extra['pool_word'] = code == -98
            resp.append(response(item=name, kind=kind, lag=lag, time=t / 1000.0, extra=extra,
                                 feats={} if name is None else {'itemno': item}))
        trials.append(dict(subject=subject,
                           info=dict(session=session, trial=trial, condition=condition),
                           pres=pres, resp=resp, raw=codes, n_pos=len(pres)))
    return trials


def _zaromb(raw, fname, what):
    blocks = parse_stride(read(os.path.join(raw, 'ZaroEtal06', fname)))
    trials = zaromb_trials(blocks)
    # check the prior-list codes and the age codes against the earlier lists
    seen = {}
    n_pli = n_pli_ok = n_old = n_old_ok = 0
    for t in trials:
        earlier = seen.setdefault((t['subject'], t['info']['session']), [])
        for p in t['pres']:
            x = p['lists_since_first_presentation']
            if x:
                n_old += 1
                n_old_ok += len(earlier) >= x and p['itemno'] in earlier[-x]
        for r in t['resp']:
            if r['kind'] == 'prior-list':
                n_pli += 1
                n_pli_ok += len(earlier) >= r['lag'] and r['extra']['response_code'] in earlier[-r['lag']]
        earlier.append({p['itemno'] for p in t['pres']})
    n_empty = sum(1 for t in trials if not t['resp'])
    notes = ['%s, file %s. 20 items per list; some items of a list were already presented on an '
             'earlier list of the session.' % (what, fname),
             'Items are item codes as strings (no word pool in the archive). README: "items range '
             'from 1-453"; the files also use the code 0 for a presented item (and codes above 453 '
             'in exp1.dat).',
             "Item features from line 3 (README \"Age of list items\"): 'age_code' is the raw code "
             '("0" not presented before; "X0" presented X lists back and not recalled then; "X1" '
             "presented X lists back and recalled then); 'lists_since_first_presentation' = X (0 for "
             "a new item) and 'recalled_on_first_presentation' (None for a new item) are the two "
             'parts of that code. %d of %d repeated items are on the list X lists back.'
             % (n_old_ok, n_old),
             'README: the header is "Subject# #Recalls Session# Trial# Condition" with the session '
             'column only in Experiment 3; all four files have these 5 fields. Condition is 1 '
             'everywhere.',
             'Line 4 codes: "-10X" is a prior-list intrusion from X lists back, stored as -(100 + X) '
             '(%d of %d name an item of the list X lists back); "-99" an extra-list intrusion (item '
             "code -1 on line 5: '<intrusion>'); \"-98\" an extra-list intrusion that is a "
             "Toronto-noun-pool word (item = its code; key 'pool_word' True)." % (n_pli_ok, n_pli),
             "Every recalled item has 'response_code' (line 5) and 'history_code' (line 6, see the "
             'README of the archive for its meaning), untouched.',
             'Line 7: "Cumulative RTs for recalled items", taken to be ms from the start of recall '
             '(the unit is not stated); seconds here.',
             '%d list(s) have no recall at all (empty lines 4-7 in the file).' % n_empty,
             'Subject numbers start at 0 in exp1 and exp2 and at 1 in exp3; the young and older '
             'groups of Experiment 2 are separate files with overlapping subject numbers.']
    return dict(trials=trials, list_features=['session'], notes=notes, items='codes')


def zaromb2006_exp1(raw):
    return _zaromb(raw, 'exp1.dat', 'Experiment 1')


def zaromb2006_exp2_young(raw):
    return _zaromb(raw, 'exp2_young.dat', 'Experiment 2, young adults')


def zaromb2006_exp2_older(raw):
    return _zaromb(raw, 'exp2_older.dat', 'Experiment 2, older adults')


def zaromb2006_exp3(raw):
    return _zaromb(raw, 'exp3.dat', 'Experiment 3 (4 sessions)')
