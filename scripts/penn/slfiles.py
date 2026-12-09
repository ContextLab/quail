"""Penn `.sl` column files -> trials (see common.py).

A `.sl` file has one tab-separated row per recall response.  GoloEtal08
(7 columns, README.rtf of the archive):

    1 subject number
    2 recall condition (0 = free recall; 1 = serial recall)
    3 list number
    4 input number (serial position in list; -999 is intrusion)
    5 output number (order in which words were outputted for this list)
    6 word index (noun pool index for outputted word; -1 is word not in pool)
    7 reaction time
"""
import glob
import os

from common import response

GOLOMB_COLUMNS = ('subject', 'condition', 'list', 'input', 'output', 'word', 'time')


def parse_sl(text, columns):
    """Rows of a .sl file -> list of dicts of ints (one per response)"""
    rows = []
    for n, line in enumerate(text.split('\n'), 1):
        if line.strip() == '':
            continue
        fields = line.rstrip('\r').split('\t')
        if fields and fields[-1] == '':
            fields = fields[:-1]
        if len(fields) != len(columns):
            raise ValueError('line %d has %d columns, expected %d' % (n, len(fields), len(columns)))
        rows.append({c: int(f) for c, f in zip(columns, fields)})
    return rows


def group_responses(rows):
    """
    Rows of one subject -> dict list number -> responses in output order.
    Checks that the output numbers of every list are 1..n.
    """
    lists = {}
    for r in rows:
        lists.setdefault(r['list'], []).append(r)
    for number, resp in lists.items():
        resp.sort(key=lambda r: r['output'])
        if [r['output'] for r in resp] != list(range(1, len(resp) + 1)):
            raise ValueError('list %d: output numbers are not 1..n' % number)
    return lists


def parse_sessions(text):
    """sessions.NNN of GoloEtal08 -> dict list number -> presentation rate"""
    rates = {}
    for line in text.split('\n'):
        tok = line.split()
        if not tok:
            continue
        if len(tok) != 5 or tok[0] != 'list':
            raise ValueError('unexpected line in sessions file: %r' % line)
        rates[int(tok[1])] = int(tok[4])
    return rates


def _read(path):
    with open(path, encoding='latin-1') as f:
        return f.read()


def golomb(raw, group):
    base = os.path.join(raw, 'GoloEtal08', 'GoloEtal08')
    pool = [l.strip() for l in _read(os.path.join(base, 'nounpool.txt')).split('\n') if l.strip()]
    cond_name = {0: 'free', 1: 'serial'}
    trials, skipped, n_empty = [], [], 0
    for path in sorted(glob.glob(os.path.join(glob.escape(os.path.join(base, group)), 'sub*.sl'))):
        sid = os.path.basename(path)[3:-3]
        words_path = os.path.join(base, group, 'sub%s.words' % sid)
        if not os.path.exists(words_path):
            skipped.append(sid)
            continue
        words = [int(x) for x in _read(words_path).split()]
        if len(words) != 800:
            raise ValueError('%s: %d word indices, expected 800' % (words_path, len(words)))
        rates = parse_sessions(_read(os.path.join(base, group, 'sessions.' + sid)))
        rows = parse_sl(_read(path), GOLOMB_COLUMNS)
        if any(r['subject'] != int(sid) for r in rows):
            raise ValueError('%s: subject number does not match the file name' % path)
        lists = group_responses(rows)
        for number in range(80):
            codes = words[number * 10:number * 10 + 10]
            pres = [{'item': pool[c - 1], 'itemno': c} for c in codes]
            resp_rows = lists.get(number, [])
            conds = {r['condition'] for r in resp_rows}
            if len(conds) > 1:
                raise ValueError('%s list %d: mixed conditions' % (path, number))
            n_empty += not resp_rows
            resp = []
            for r in resp_rows:
                t = r['time'] / 1000.0
                if r['input'] > 0:
                    if codes[r['input'] - 1] != r['word']:
                        raise ValueError('%s list %d: word index does not match' % (path, number))
                    resp.append(response(pos=r['input'], time=t))
                elif r['input'] == -999:
                    if r['word'] in codes:
                        raise ValueError('%s list %d: intrusion is on the list' % (path, number))
                    earlier = [k for k in range(number) if r['word'] in words[k * 10:k * 10 + 10]]
                    known = r['word'] > 0
                    resp.append(response(
                        item=pool[r['word'] - 1] if known else None, kind='intrusion', time=t,
                        feats={'itemno': r['word']} if known else {},
                        extra={'on_earlier_list': bool(earlier) if known else None,
                               'lists_back': number - earlier[-1] if earlier else None}))
                else:
                    raise ValueError('%s list %d: input number %d' % (path, number, r['input']))
            trials.append(dict(
                subject=int(sid),
                info=dict(list_number=number, session=1 if number < 40 else 2,
                          practice=number % 40 < 4,
                          condition=cond_name[conds.pop()] if conds else None,
                          presentation_rate=rates[number]),
                pres=pres, resp=resp, raw=[r['input'] for r in resp_rows], n_pos=10))
    notes = ['%s adults: free recall and serial recall mixed within subject, 80 lists of 10 words '
             'per subject, all in this one egg in list order. The feature \'condition\' is \'free\' '
             "or 'serial' (column 2 of the .sl file: 0 = free recall, 1 = serial recall): select "
             'lists by condition before analyzing.' % group.capitalize(),
             'README: "Lists 0-39 were completed during the first session; lists 40-79 were from the '
             'second session. Lists 0-3 and 40-43 were practice lists." Features: list_number, '
             'session (1 or 2), practice (True for lists 0-3 and 40-43; practice lists ARE in the '
             'egg), presentation_rate (800, 1200 or 2400, from sessions.NNN; the unit, presumably ms '
             'per word, is not stated).',
             'A list without any response has no rows in the .sl file, so its condition is not '
             'recorded: %d such list(s) are in the egg with no recalls and condition None.' % n_empty,
             "The file marks intrusions (input number -999) without saying which kind: recall_type "
             "is 'intrusion'. Derived by the converter from the .words file: 'on_earlier_list' (the "
             "word was presented on an earlier list of this subject) and 'lists_back' (how many "
             "lists before, counting all 80 lists). A word index of -1 (not in the pool) is "
             "'<intrusion>'.",
             'Words from nounpool.txt (word index = line number, 1-based); every correct recall in '
             'the .sl files carries the index of the word at its input position.',
             'Recall times: column 7 ("reaction time"), non-decreasing within every list, taken to '
             'be ms from the start of recall (unit not stated); seconds here.']
    if skipped:
        notes.append('Subject(s) %s left out: the .words file (presented lists) is missing from the '
                     'archive.' % ', '.join(skipped))
    return dict(trials=trials, notes=notes, items='words',
                list_features=['condition', 'session', 'practice', 'presentation_rate'])


def golomb2008_young(raw):
    return golomb(raw, 'young')


def golomb2008_older(raw):
    return golomb(raw, 'older')
