"""
Builds quail/data/frfr.egg from the eggs of the FRFR experiments

Source: Manning, J. R., Whitaker, E. C., Fitzpatrick, P. C., Lee, M. R.,
Frantz, A. M., Bollinger, B. J., Romanova, D., Field, C. E., & Heusser, A. C.
(2023). Feature and order manipulations in a free recall task affect memory
for current and future lists. PsyArXiv. https://doi.org/10.31234/osf.io/erzfp

Data: the 11 eggs (exp1.egg ... exp12.egg; there is no exp9) that
https://github.com/ContextLab/FRFR-analyses (code/dataloader.py) downloads
from Dropbox. They were saved by quail 0.2.x under Python 2 (HDF5) and are
read with quail.load_egg.

What the script does:

- Conditions: each file is one condition, named as in the paper and in
  code/dataloader.py of FRFR-analyses (`descriptions`): exp1 'feature-rich',
  exp2 'category', exp3 'color', exp4 'length', exp5 'first letter',
  exp6 'location', exp7 'reduced (early)', exp8 'reduced (late)', exp10
  'size', exp11 'adaptive', exp12 'reduced'.
- List labels: 'early' (lists 1-8) or 'late' (lists 9-16) in every condition
  except 'adaptive', whose lists get the labels that exp11.egg holds for each
  participant in meta['listgroup'] ('init', 'random', 'destabilize',
  'stabilize'; the counterbalanced batch order of the paper).
  code/dataloader.py (get_listgroups) labels lists the same way.
- Both are stored in the egg's meta data, one entry per subject:
  meta['condition'] (a name) and meta['listgroup'] (16 labels); pass them to
  analyze as subjgroup and listgroup. meta['source'] names the file and the
  subject's index in it (e.g. 'exp3:27').
- Features: named as in quail's 'automatic' example data (category, color,
  firstLetter, location, size, wordLength, temporal). exp11.egg names three
  of them differently: pos -> location, first_letter -> firstLetter,
  length -> wordLength. Values are kept as the files hold them (categories in
  upper case, sizes in lower case in every file, as in 'automatic').
- Presented items: the files' items, in order. Recalled items: the files'
  words, in order. A word on the list is given the features of the presented
  item (the files give it the same ones: checked); a word that was not
  presented on the list (an intrusion) is given only 'item'. Recalled
  'temporal' is left to quail (the serial position of the presented item;
  NaN for intrusions): the files' 'temporal' values for intrusions are not
  serial positions.
- Empty recalls: in 7 lists the files hold a recalled word '' (an empty field
  of the comma-separated transcript, e.g. "TOOTH,,GRANITE", which
  quail 0.2.x's loadEL kept and quail's loadEL now drops). They are dropped.

Usage: python scripts/make_frfr_egg.py <folder with exp*.egg> [output]
(output defaults to quail/data/frfr.egg)
"""
import os
import sys

import numpy as np
import pandas as pd

import quail

CONDITIONS = {
    'exp1': 'feature-rich',
    'exp2': 'category',
    'exp3': 'color',
    'exp4': 'length',
    'exp5': 'first letter',
    'exp6': 'location',
    'exp7': 'reduced (early)',
    'exp8': 'reduced (late)',
    'exp10': 'size',
    'exp11': 'adaptive',
    'exp12': 'reduced',
}
FILES = ['exp1', 'exp2', 'exp3', 'exp4', 'exp5', 'exp6', 'exp7', 'exp8',
         'exp10', 'exp11', 'exp12']
RENAME = {'pos': 'location', 'first_letter': 'firstLetter', 'length': 'wordLength'}
FEATURES = ['color', 'location', 'category', 'firstLetter', 'size', 'wordLength']
DIST_FUNCS = {'category': 'match', 'color': 'euclidean', 'firstLetter': 'match',
              'location': 'euclidean', 'size': 'match', 'wordLength': 'euclidean',
              'temporal': 'euclidean'}
ADAPTIVE_LABELS = {'init', 'random', 'destabilize', 'stabilize'}
N_LISTS = 16
LIST_LENGTH = 16
REFERENCE = ('Manning, J. R., Whitaker, E. C., Fitzpatrick, P. C., Lee, M. R., '
             'Frantz, A. M., Bollinger, B. J., Romanova, D., Field, C. E., & '
             'Heusser, A. C. (2023). Feature and order manipulations in a free '
             'recall task affect memory for current and future lists. '
             'PsyArXiv. https://doi.org/10.31234/osf.io/erzfp')


def _is_word(x):
    return isinstance(x, str)


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def convert(name, egg, stats):
    """The subjects of one source egg: (pres, rec, listgroups)"""
    pres_out, rec_out, groups = [], [], []
    subjects = egg.pres.index.levels[0].values.tolist()
    if name == 'exp11':
        listgroups = [[str(x) for x in lg] for lg in egg.meta['listgroup']]
        if len(listgroups) != len(subjects):
            raise ValueError('exp11: %d list labels for %d subjects'
                             % (len(listgroups), len(subjects)))
    for si, s in enumerate(subjects):
        P = egg.pres.loc[s]
        R = egg.rec.loc[s]
        if P.shape != (N_LISTS, LIST_LENGTH):
            raise ValueError('%s subject %s: presented shape %s' % (name, s, P.shape))
        subj_pres, subj_rec = [], []
        for li in range(N_LISTS):
            items = []
            for pos, cell in enumerate(P.iloc[li].values):
                new = {RENAME.get(k, k): v for k, v in cell.items()}
                if sorted(new) != sorted(FEATURES + ['item', 'temporal']):
                    raise ValueError('%s %s %d: presented keys %s' % (name, s, li, sorted(new)))
                if new['temporal'] != pos:
                    raise ValueError('%s %s %d: temporal %r at position %d'
                                     % (name, s, li, new['temporal'], pos))
                item = {k: new[k] for k in FEATURES}
                item['item'] = new['item']
                item['temporal'] = pos
                items.append(item)
            words = [it['item'] for it in items]
            recalls = []
            for cell in R.iloc[li].values:
                if not isinstance(cell, dict) or not _is_word(cell.get('item')):
                    continue  # padding
                word = cell['item']
                if word == '':
                    stats['empty recalls dropped'] += 1
                    continue
                if word in words:
                    src = items[words.index(word)]
                    feats = {RENAME.get(k, k): v for k, v in cell.items()}
                    # where the files give a recalled list word its features,
                    # they are those of the presented item, and 'temporal' is
                    # its serial position (a cell with 'item' and 'temporal'
                    # only holds the output position: not checked)
                    keys = FEATURES + ['temporal'] if 'category' in feats else []
                    for k in keys:
                        if k not in feats or not _same(feats[k], src[k]):
                            raise ValueError('%s %s %d: recalled %r has %s=%r, presented %r'
                                             % (name, s, li, word, k, feats[k], src[k]))
                    stats['recalls on the list'] += 1
                    recalls.append({k: v for k, v in src.items() if k != 'temporal'})
                else:
                    stats['intrusions'] += 1
                    recalls.append({'item': word})
            subj_pres.append(items)
            subj_rec.append(recalls)
        pres_out.append(subj_pres)
        rec_out.append(subj_rec)
        if name == 'exp11':
            labels = listgroups[si]
            if len(labels) != N_LISTS or not set(labels) <= ADAPTIVE_LABELS:
                raise ValueError('exp11 subject %d: list labels %r' % (si, labels))
        else:
            labels = ['early'] * 8 + ['late'] * 8
        groups.append(labels)
    return pres_out, rec_out, groups


def build(folder):
    pres, rec, condition, listgroup, source = [], [], [], [], []
    stats = {'empty recalls dropped': 0, 'recalls on the list': 0, 'intrusions': 0}
    for name in FILES:
        egg = quail.load_egg(os.path.join(folder, name + '.egg'))
        p, r, g = convert(name, egg, stats)
        pres.extend(p)
        rec.extend(r)
        listgroup.extend(g)
        condition.extend([CONDITIONS[name]] * len(p))
        source.extend(['%s:%d' % (name, i) for i in range(len(p))])
        print(name, CONDITIONS[name], len(p), 'subjects', flush=True)
    meta = {
        'description': 'Free recall of 16 lists of 16 words by 452 participants '
                       'in 11 conditions. meta["condition"]: the condition of '
                       'each participant; meta["listgroup"]: the label of each '
                       'list ("early"/"late": lists 1-8/9-16; adaptive '
                       'condition: "init", "random", "destabilize", '
                       '"stabilize"); meta["source"]: file and index of the '
                       'participant in the FRFR-analyses data.',
        'reference': REFERENCE,
        'doi': '10.31234/osf.io/erzfp',
        'data': 'https://github.com/ContextLab/FRFR-analyses (code/dataloader.py: '
                'exp1.egg ... exp12.egg)',
        'condition': condition,
        'listgroup': listgroup,
        'source': source,
    }
    egg = quail.Egg(pres=pres, rec=rec, dist_funcs=dict(DIST_FUNCS), meta=meta)
    return egg, stats


if __name__ == '__main__':
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'quail', 'data',
        'frfr.egg')
    egg, stats = build(sys.argv[1])
    egg.save(out)
    print('wrote', out, egg.n_subjects, 'subjects;', stats)
    print(pd.Series(egg.meta['condition']).value_counts().to_dict())
