"""Converters of the Penn Computational Memory Lab archive (scripts/penn).

The parsing helpers are tested on short excerpts copied from the real data
files (the source file is named next to each excerpt).  The end-to-end tests
convert real datasets, which are not part of the repository: set the
environment variable QUAIL_PENN_RAW to the folder that holds the unpacked
archives (one folder per archive: HowaKaha99/, PolyEtal09/, ...; see
scripts/penn/README.md).  They are skipped when it is not set or when the
folder of a dataset is missing.
"""
import math
import os
import re
import sys
import warnings

import numpy as np
import pytest

import quail

PENN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    os.pardir, 'scripts', 'penn')

# the converters are scripts of the repository, not part of the installed
# package: where the tests run without them (a copy of tests/ next to an
# installed wheel, for example) there is nothing to test here.  When the
# folder is present the imports below are not guarded, so a converter that
# fails to import is an error, not a skip.
if not os.path.isfile(os.path.join(PENN, 'common.py')):
    pytest.skip('the Penn converters (scripts/penn) are not available: '
                'looked in ' + os.path.normpath(PENN),
                allow_module_level=True)

sys.path.insert(0, PENN)

import common  # noqa: E402
import convert_all  # noqa: E402
import slfiles  # noqa: E402
import specs  # noqa: E402
import textblock as tb  # noqa: E402
from archives import ARCHIVES  # noqa: E402

RAW = os.environ.get('QUAIL_PENN_RAW')


# 5-line blocks -----------------------------------------------------------------

# HowaKaha99/HowaKaha99/Immed.dat, lines 1-5 (first trial)
IMMED_FIRST = ('111\t1\t5\t0\n'
               '141\t214\t136\t142\t447\t179\t445\t313\t208\t324\t68\t147\t\n'
               '11\t8\t12\t6\t\n'
               '68\t313\t147\t179\t\n'
               '1817\t506\t763\t1429\t\n')

# HowaKaha99/HowaKaha99/Immed.dat, trial with header "131 1 6 0": one field
# of line 3 holds two codes separated by a space
IMMED_SPACE = ('131\t1\t6\t0\n'
               '251\t37\t272\t35\t268\t109\t127\t378\t90\t131\t337\t427\t\n'
               '7\t9\t12\t11\t-300\t-100 -500\t8\t\n'
               '127\t90\t427\t337\t481\t481\t481\t378\t\n'
               '1061\t395\t645\t659\t2359\t7799\t5259\t978\t\n')

# HowaKaha99/HowaKaha99/Delay.dat, lines 223-228: a stray blank line between
# line 3 and line 4 of the trial
DELAY_BROKEN = ('148\t1\t14\t1\n'
                '24\t106\t410\t378\t265\t429\t364\t477\t110\t422\t330\t236\t\n'
                '11\t7\t-100\t-100\t\n'
                '\n'
                '330\t364\t481\t481\t\n'
                '6720\t7239\t13371\t2615\t\n')

# HowaEtal07/DAJM-data/DAJM.dat, trials with headers "100 1 1 0" and "100 1 2 3"
DAJM_TWO = ('100\t1\t1\t0\n'
            'manner\tworker\tsenate\tmeantime\tincome\tclothing\tcorner\tmaker\tjersey\tblanket\t\n'
            '10\t3\t-99\t1\t\n'
            'blanket\tsenate\t-99\tmanner\t\n'
            '595\t1636\t1275\t1325\t\n'
            '\n'
            '100\t1\t2\t3\n'
            'meaning\tcouple\tfever\tcompass\tplanet\tlimit\tdealer\thammer\tlimit\tcluster\t\n'
            '6\t10\t7\t-110\t4\t8\t\n'
            'limit\tcluster\tdealer\tblanket\tcompass\thammer\t\n'
            '1200\t777\t1088\t7750\t3025\t10150\t\n')


def test_parse_blocks_reads_a_trial():
    blocks, n_joined = tb.parse_blocks(IMMED_FIRST)
    assert n_joined == 0 and len(blocks) == 1
    header, pres, pos, items, times = blocks[0]
    assert tb.ints(header) == [111, 1, 5, 0]
    assert len(pres) == 12 and pres[0] == '141' and pres[-1] == '147'
    assert tb.ints(pos) == [11, 8, 12, 6]
    assert tb.ints(items) == [68, 313, 147, 179]
    # the recalled item codes are the presented codes at those positions
    assert [tb.ints(pres)[p - 1] for p in tb.ints(pos)] == tb.ints(items)


def test_parse_blocks_joins_a_trial_split_by_a_stray_blank_line():
    blocks, n_joined = tb.parse_blocks(IMMED_FIRST + '\n' + DELAY_BROKEN + '\n' + IMMED_FIRST)
    assert n_joined == 1 and len(blocks) == 3
    assert tb.ints(blocks[1][0]) == [148, 1, 14, 1]
    assert tb.ints(blocks[1][2]) == [11, 7, -100, -100]
    assert tb.ints(blocks[1][3]) == [330, 364, 481, 481]
    assert tb.ints(blocks[2][0]) == [111, 1, 5, 0]


def test_parse_blocks_rejects_a_block_that_cannot_be_repaired():
    lines = IMMED_FIRST.split('\n')
    with pytest.raises(ValueError):
        tb.parse_blocks('\n'.join(lines[:4]) + '\n\n' + IMMED_FIRST)   # 4 lines, then 5
    with pytest.raises(ValueError):
        tb.parse_blocks('\n'.join(lines[:3]) + '\n')                    # incomplete at the end


def test_two_codes_in_one_field_are_split():
    blocks, _ = tb.parse_blocks(IMMED_SPACE)
    pos = tb.ints(blocks[0][2])
    assert pos == [7, 9, 12, 11, -300, -100, -500, 8]
    assert len(pos) == len(tb.ints(blocks[0][3])) == len(tb.floats(blocks[0][4])) == 8


def test_decode_position():
    assert tb.decode_position(7, 'lag_pos') == ('correct', 7, None, None)
    assert tb.decode_position(-99, 'lag_pos') == ('extra-list', None, None, None)
    # codes seen in KahaEtal02 / HowaEtal07: -(100 x lists back + position)
    assert tb.decode_position(-104, 'lag_pos') == ('prior-list', None, 1, 4)
    assert tb.decode_position(-3110, 'lag_pos') == ('prior-list', None, 31, 10)
    assert tb.decode_position(-4703, 'lag_pos') == ('prior-list', None, 47, 3)
    # HowaKaha99 Exp. 1: -(100 x lists back)
    assert tb.decode_position(-300, 'lag_only') == ('prior-list', None, 3, None)
    assert tb.decode_position(-1000, 'lag_only') == ('prior-list', None, 10, None)
    # a code of Delay.dat (trial "131 1 25 1") that fits neither form
    with pytest.raises(ValueError):
        tb.decode_position(-8, 'lag_only')
    with pytest.raises(ValueError):
        tb.decode_position(-104, 'lag_only')
    with pytest.raises(ValueError):
        tb.decode_position(-200, 'lag_pos')


def test_cumulative_seconds_sums_inter_response_times():
    times = tb.cumulative_seconds([1817, 506, 763, 1429])       # Immed.dat, first trial
    assert times == pytest.approx([1.817, 2.323, 3.086, 4.515])


def test_five_line_trials_with_numbers():
    blocks, _ = tb.parse_blocks(IMMED_SPACE)
    counters = {}
    trials = tb.five_line_trials(
        blocks, style='lag_only', pres_name=lambda f: 'w' + f,
        resp_name=lambda f: None if f == '481' else 'w' + f,
        info=lambda h: (h[0], dict(trial=h[2])), counters=counters)
    t = trials[0]
    assert t['subject'] == 131 and t['info'] == {'trial': 6} and t['n_pos'] == 12
    assert t['raw'] == [7, 9, 12, 11, -300, -100, -500, 8]
    assert [r['pos'] for r in t['resp']] == [7, 9, 12, 11, None, None, None, 8]
    assert [r['kind'] for r in t['resp']][4:7] == ['prior-list'] * 3
    assert [r['lag'] for r in t['resp']][4:7] == [3, 1, 5]
    assert all(r['item'] is None for r in t['resp'][4:7])           # 481: word unknown
    assert t['resp'][-1]['time'] == pytest.approx(19.155)
    assert counters == {}


def test_five_line_trials_with_words():
    blocks, _ = tb.parse_blocks(DAJM_TWO)
    trials = tb.five_line_trials(
        blocks, style='lag_pos', words=True, pres_name=str,
        resp_name=lambda f: None if f == '-99' else f,
        info=lambda h: (h[0], dict(trial=h[2], condition=h[3])))
    first, second = trials
    assert [p['item'] for p in first['pres']][:3] == ['manner', 'worker', 'senate']
    assert [r['pos'] for r in first['resp']] == [10, 3, None, 1]
    assert first['resp'][2]['kind'] == 'extra-list' and first['resp'][2]['item'] is None
    # -110: one list back, position 10 = 'blanket', which is what line 4 says
    pli = second['resp'][3]
    assert (pli['kind'], pli['lag'], pli['extra']['prior_position'], pli['item']) == \
        ('prior-list', 1, 10, 'blanket')
    assert first['pres'][pli['extra']['prior_position'] - 1]['item'] == 'blanket'
    # 'limit' is presented twice (positions 6 and 9); its recall is coded 6
    assert [p['item'] for p in second['pres']].count('limit') == 2
    assert second['resp'][0]['pos'] == 6


# 7-line blocks (ZaroEtal06) ------------------------------------------------------

# ZaroEtal06/exp2_older.dat, lines 2449-2464: a trial with 5 recalls followed
# by a trial without recalls (lines 4-7 empty)
ZAROMB_TWO = ('21\t5\t1\t13\t1\n'
              '408\t188\t314\t97\t260\t274\t153\t163\t125\t159\t235\t154\t341\t115\t353\t401\t229\t104\t158\t398\t\n'
              '0\t0\t0\t0\t20\t0\t0\t0\t20\t30\t0\t11\t0\t0\t30\t0\t10\t0\t0\t0\t\n'
              '13\t2\t-101\t-102\t15\t\n'
              '341\t188\t169\t100\t353\t\n'
              '777\t777\t-110\t-210\t300\t\n'
              '4509\t5631\t8268\t19977\t87313\t\n'
              '\n'
              '21\t0\t1\t14\t1\n'
              '342\t396\t407\t379\t19\t32\t114\t101\t304\t388\t427\t74\t12\t415\t198\t453\t239\t326\t103\t116\t\n'
              '0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t\n'
              '\n\n\n\n\n')


def test_parse_stride_keeps_a_trial_without_recalls():
    blocks = tb.parse_stride(ZAROMB_TWO)
    assert len(blocks) == 2
    assert tb.ints(blocks[0][0]) == [21, 5, 1, 13, 1]
    assert tb.ints(blocks[1][0]) == [21, 0, 1, 14, 1]
    assert [len(tb.ints(line)) for line in blocks[1][3:]] == [0, 0, 0, 0]
    # splitting on blank lines would not work for this file
    with pytest.raises(ValueError):
        tb.parse_blocks(ZAROMB_TWO, n_lines=7)


def test_zaromb_trials():
    trials = tb.zaromb_trials(tb.parse_stride(ZAROMB_TWO))
    first, empty = trials
    assert first['subject'] == 21 and first['info'] == dict(session=1, trial=13, condition=1)
    assert first['n_pos'] == 20 and first['raw'] == [13, 2, -101, -102, 15]
    assert [r['pos'] for r in first['resp']] == [13, 2, None, None, 15]
    assert [(r['kind'], r['lag'], r['item']) for r in first['resp'][2:4]] == \
        [('prior-list', 1, '169'), ('prior-list', 2, '100')]
    assert [r['time'] for r in first['resp']] == pytest.approx([4.509, 5.631, 8.268, 19.977, 87.313])
    # age code 11: presented 1 list back and recalled then
    item = first['pres'][11]
    assert (item['item'], item['age_code'], item['lists_since_first_presentation'],
            item['recalled_on_first_presentation']) == ('154', 11, 1, True)
    assert first['pres'][0]['recalled_on_first_presentation'] is None
    assert first['pres'][4]['lists_since_first_presentation'] == 2
    assert first['pres'][4]['recalled_on_first_presentation'] is False
    assert empty['resp'] == [] and empty['raw'] == [] and len(empty['pres']) == 20


def test_decode_zaromb_position():
    assert tb.decode_zaromb_position(15) == ('correct', 15, None)
    assert tb.decode_zaromb_position(-101) == ('prior-list', None, 1)
    assert tb.decode_zaromb_position(-112) == ('prior-list', None, 12)
    assert tb.decode_zaromb_position(-99) == ('extra-list', None, None)
    assert tb.decode_zaromb_position(-98) == ('extra-list', None, None)
    with pytest.raises(ValueError):
        tb.decode_zaromb_position(-5)


# .sl files -----------------------------------------------------------------------

# GoloEtal08/GoloEtal08/young/sub100.sl, lines 1-14
SL_HEAD = ('100\t0\t0\t10\t1\t785\t1791\n100\t0\t0\t1\t2\t72\t3034\n100\t0\t0\t9\t3\t730\t3582\n'
           '100\t0\t0\t7\t4\t146\t5727\n100\t0\t1\t9\t1\t245\t1646\n100\t0\t1\t10\t2\t117\t2199\n'
           '100\t0\t1\t8\t3\t491\t3111\n100\t0\t1\t2\t4\t822\t6766\n100\t0\t2\t10\t1\t251\t2562\n'
           '100\t0\t2\t8\t2\t113\t3115\n100\t0\t2\t9\t3\t607\t3959\n100\t0\t2\t7\t4\t583\t4902\n'
           '100\t0\t3\t-999\t1\t54\t2535\n100\t0\t3\t9\t2\t479\t3038\n')
# GoloEtal08/GoloEtal08/young/sub100.words, first 20 of the 800 indices (lists 0 and 1)
WORDS_HEAD = [72, 305, 433, 520, 742, 99, 146, 231, 730, 785,
              163, 822, 784, 317, 169, 569, 377, 491, 245, 117]
# GoloEtal08/GoloEtal08/young/sessions.100, lines 1-3
SESSIONS_HEAD = 'list 0 10 1 800 \nlist 1 10 1 800 \nlist 2 10 1 800 \n'


def test_parse_sl():
    rows = slfiles.parse_sl(SL_HEAD, slfiles.GOLOMB_COLUMNS)
    assert len(rows) == 14
    assert rows[0] == dict(subject=100, condition=0, list=0, input=10, output=1, word=785, time=1791)
    lists = slfiles.group_responses(rows)
    assert sorted(lists) == [0, 1, 2, 3]
    assert [r['input'] for r in lists[0]] == [10, 1, 9, 7]
    # the word index of a response is the presented word at its input position
    for number in (0, 1):
        for r in lists[number]:
            assert WORDS_HEAD[number * 10 + r['input'] - 1] == r['word']
    assert lists[3][0]['input'] == -999 and lists[3][0]['word'] == 54
    with pytest.raises(ValueError):
        slfiles.parse_sl('100\t0\t0\t10\t1\t785\n', slfiles.GOLOMB_COLUMNS)


def test_group_responses_checks_output_numbers():
    rows = slfiles.parse_sl(SL_HEAD, slfiles.GOLOMB_COLUMNS)
    del rows[1]                         # output number 2 of list 0 is gone
    with pytest.raises(ValueError):
        slfiles.group_responses(rows)


def test_parse_sessions():
    assert slfiles.parse_sessions(SESSIONS_HEAD) == {0: 800, 1: 800, 2: 800}
    with pytest.raises(ValueError):
        slfiles.parse_sessions('list 0 10 800\n')


# eggs from trials ----------------------------------------------------------------

def dajm_egg():
    blocks, _ = tb.parse_blocks(DAJM_TWO)
    trials = tb.five_line_trials(
        blocks, style='lag_pos', words=True, pres_name=str,
        resp_name=lambda f: None if f == '-99' else f,
        info=lambda h: (h[0], dict(trial=h[2], condition=h[3])))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return common.build_egg(trials, dict(name='excerpt'), list_features=['condition']), trials


def test_build_egg_from_real_excerpt():
    egg, trials = dajm_egg()
    assert (egg.n_subjects, egg.n_lists, egg.list_length) == (1, 2, 10)
    assert egg.meta['subjects'] == [100] and egg.meta['n_lists_per_subject'] == [2]
    assert egg.meta['lists'] == [[dict(trial=1, condition=0), dict(trial=2, condition=3)]]
    first = egg.pres.iloc[0, 0]
    assert first == {'item': 'manner', 'temporal': 0, 'condition': 0}
    rec = egg.rec.iloc[0]
    assert [c['item'] for c in rec[:4]] == ['blanket', 'senate', common.INTRUSION, 'manner']
    assert rec[0]['temporal'] == 9 and rec[0]['recall_type'] == 'correct'
    assert rec[2]['recall_type'] == 'extra-list' and math.isnan(rec[2]['temporal'])
    assert egg.rec.iloc[1, 3]['recall_type'] == 'prior-list'
    assert egg.rec.iloc[1, 3]['intrusion_lag'] == 1
    np.testing.assert_allclose(egg.get_rec_onsets().iloc[0, :4], [0.595, 2.231, 3.506, 4.831])
    # quail's own analyses agree with the raw codes
    result = common.validate(egg, trials)
    assert result['n_intrusions'] == 2 and result['n_repeats'] == 0
    assert result['accuracy'] == pytest.approx((3 / 10 + 5 / 10) / 2)


def test_raw_summary_counts_repeats_and_repeat_codes():
    trials = [dict(subject=1, raw=[3, 1, -2, 3, -1], n_pos=4),
              dict(subject=1, raw=[], n_pos=4)]
    s = common.raw_summary(trials, repeat_codes=(-2,))
    assert (s['n_repeats'], s['n_intrusions'], s['n_responses']) == (2, 1, 5)
    np.testing.assert_allclose(s['accuracy'], [0.25])
    np.testing.assert_allclose(s['spc'], [[0.5, 0, 0.5, 0]])
    with pytest.raises(ValueError):
        common.raw_summary([dict(subject=1, raw=[5], n_pos=4)])


def test_same_item_positions_and_kth_presentation():
    assert common.same_item_positions(['a', 'b', 'c']) == {}
    assert common.same_item_positions(['a', 'b', 'a', 'c', 'b', 'a']) == {1: [3, 6], 2: [5]}
    # the file codes every recall of a twice-presented item with its first
    # position: the second recall is the second presentation, a third is a repeat
    assert common.kth_presentation([5, 2, 5, 5], {5: [9]}) == [5, 2, 9, 5]
    assert common.kth_presentation([5, 2, 5], None) == [5, 2, 5]


def test_twice_presented_item_validates_against_quail():
    # d is presented at positions 2 and 4 and recalled twice (coded 2 both times)
    words = ['c', 'd', 'e', 'd']
    trials = [dict(subject=1, n_pos=4, raw=[2, 1, 2], info={},
                   same_item=common.same_item_positions(words),
                   pres=[dict(item=w) for w in words],
                   resp=[common.response(pos=x, item=w)
                         for w, x in (('d', 2), ('c', 1), ('d', 2))])]
    s = common.raw_summary(trials)
    assert s['n_repeats'] == 0
    np.testing.assert_allclose(s['spc'], [[1, 1, 0, 1]])
    without = common.raw_summary([dict(trials[0], same_item=None)])
    assert without['n_repeats'] == 1
    np.testing.assert_allclose(without['spc'], [[1, 1, 0, 0]])
    egg = common.build_egg(trials, {})
    result = common.validate(egg, trials)
    assert result['n_repeats'] == 0 and result['accuracy'] == pytest.approx(0.75)


def test_howard2007_lists_with_a_repeated_word_validate():
    if not RAW or not os.path.isdir(os.path.join(RAW, 'HowaEtal07')):
        pytest.skip('QUAIL_PENN_RAW is not set or has no folder HowaEtal07')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        egg, trials, repeat_codes = convert_all.convert('HowaEtal07a', RAW)
        result = common.validate(egg, trials, repeat_codes)
    coded = sum(len(p) - len(set(p)) for p in ([x for x in t['raw'] if x > 0] for t in trials))
    assert (result['n_subjects'], result['n_trials']) == (293, 14017)
    # repeats in the codes of the file: 3466; 721 of them are second recalls
    # of a twice-presented word, which quail takes as its second presentation
    assert coded == 3466 and result['n_repeats'] == 2745


def test_murdock_codes_past_the_list_end_become_intrusions():
    import positions
    # two response rows of list length 30 (padded with 0), with a code past the end (31)
    # and an undefined code (-7) put in
    rows = [[30, 29, 27, 23, 17, 14, 16, 0], [1, 5, 29, -1, 16, 22, 13, 0]]
    rows[0][1], rows[1][2] = 31, -7
    out, recoded, counts = positions.recode_codes(rows, 30)
    assert out.tolist() == [[30, -1, 27, 23, 17, 14, 16, 0], [1, 5, -1, -1, 16, 22, 13, 0]]
    assert recoded == {(0, 1): 31, (1, 2): -7}
    assert counts == {'past_list_end': 1, 'undefined': 1}


def test_murdock_meta_counts_recoded_codes():
    if not RAW or not os.path.isdir(os.path.join(RAW, 'LohnKaha14b')):
        pytest.skip('QUAIL_PENN_RAW is not set or has no folder LohnKaha14b')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        egg, trials, repeat_codes = convert_all.convert_part('Murd62a-ll30pr1', RAW)
    assert egg.meta['recoded_codes'] == {'past_list_end': 0, 'undefined': 0}
    assert all('source_code' in r for t in trials for r in [x['extra'] for x in t['resp']])


def test_save_and_reload(tmp_path):
    egg, _ = dajm_egg()
    size = common.save_and_reload(egg, str(tmp_path / 'excerpt.egg'))
    assert size > 0


NAME = r'[A-Z][a-z]{3}([A-Z][a-z]{3}|Etal)?\d{2}[a-z]?'


def test_every_egg_names_a_catalogd_archive():
    assert len(specs.EGGS) == len(set(specs.EGGS))
    for name, (archive, experiment) in specs.EGGS.items():
        # one egg per study, named by its cdl.bib key
        assert re.fullmatch(NAME, name), name
        assert archive in ARCHIVES and experiment
        src = ARCHIVES[archive]
        assert len(src['sha256']) == 64 and src['source_url'].startswith('http://web.archive.org/')
    for part, (archive, experiment, family, loader) in specs.PARTS.items():
        # <cdl.bib key>[-<lower-case label>], e.g. HowaKaha99-exp1-immediate
        assert re.fullmatch(NAME + r'(-[a-z0-9]+)*', part), part
        assert archive in ARCHIVES and family in specs.REPEAT_CODES and callable(loader)
    for archive, experiment, reason in specs.SKIPPED:
        assert archive in ARCHIVES and reason


def test_every_part_is_converted_once():
    """Each part of the archive is in exactly one egg: alone (the egg has its name) or as
    a part of a study; the parts of a study come from one archive and have labels."""
    used = []
    for name in specs.EGGS:
        if name in specs.STUDIES:
            study = specs.STUDIES[name]
            assert study['design'] in ('between', 'within', 'mixed') and study['evidence']
            parts = [p for p, _, _ in study['parts']]
            assert len(parts) > 1 and all(p.startswith(name + '-') for p in parts)
            assert {specs.PARTS[p][0] for p in parts} == {specs.EGGS[name][0]}
            conditions = [c for _, c, _ in study['parts']]
            groups = [g for _, _, g in study['parts']]
            assert all(c is None or re.fullmatch(r'[a-z0-9-]+', c) for c in conditions)
            assert all(g is None or callable(g) or re.fullmatch(r'[a-z0-9-]+', g) for g in groups)
            # between: different condition labels; within: the same, with list groups
            between = len(set(conditions)) > 1
            within = any(g is not None for g in groups)
            assert study['design'] == {(True, False): 'between', (False, True): 'within',
                                       (True, True): 'mixed'}[(between, within)]
            used += parts
        else:
            used.append(name)
    assert sorted(used) == sorted(specs.PARTS)
    assert len(specs.EGGS) == 16


# real datasets -------------------------------------------------------------------

# egg name -> what the catalog (notes/penn/catalog.md) and the READMEs say:
# subjects, lists of the subject with most lists, total lists, list length,
# intrusions, repeats (None where the catalog gives no number), recall times
EXPECTED = {
    # .mat struct family
    'PolyEtal09b': dict(subjects=45, max_lists=34, trials=1394, ll=24, intrusions=638, repeats=479, times=True),
    'PolyEtal09a': dict(subjects=24, max_lists=12, trials=288, ll=12, intrusions=70, repeats=31, times=True),
    'MillEtal13': dict(subjects=14, max_lists=29, trials=382, ll=16, intrusions=213, repeats=130, times=True),
    'HealKaha16-older': dict(subjects=38, max_lists=24, trials=912, ll=16, intrusions=827, repeats=657, times=True),
    # 5-line text blocks
    # 664 trials in Delay.dat, less subject 109 trial 18 (in both files; left out)
    'HowaKaha99-exp1-delayed': dict(subjects=62, max_lists=16, trials=663, ll=12, intrusions=None, repeats=None, times=True),
    'KahaEtal02-exp2-young': dict(subjects=25, max_lists=23, trials=575, ll=10, intrusions=None, repeats=None, times=True),
    # 7-line text blocks
    'ZaroEtal06-exp2-older': dict(subjects=42, max_lists=14, trials=588, ll=20, intrusions=None, repeats=None, times=True),
    # .sl column files
    'GoloEtal08-young': dict(subjects=36, max_lists=80, trials=2880, ll=10, intrusions=1799, repeats=None, times=True),
    # positions only (Murdock 1962)
    'Murd62a-ll20pr1': dict(subjects=15, max_lists=80, trials=1200, ll=20, intrusions=926, repeats=None, times=False),
    # one egg for the six conditions (15 subjects each, 80 lists; one subject of LL 15 has 79)
    'Murd62a': dict(subjects=90, max_lists=80, trials=7199, ll=[10, 15, 20, 30, 40], intrusions=None, repeats=None, times=False),
    # the four groups of the two experiments (31 + 28 + 25 + 25 subjects)
    'KahaEtal02': dict(subjects=109, max_lists=33, trials=None, ll=10, intrusions=None, repeats=None, times=True),
}


@pytest.fixture(scope='module', params=sorted(EXPECTED))
def converted(request):
    name = request.param
    if not RAW:
        pytest.skip('QUAIL_PENN_RAW is not set')
    # an egg of specs.EGGS, or one part of a study converted on its own
    archive = (specs.EGGS.get(name) or specs.PARTS[name])[0]
    if not os.path.isdir(os.path.join(RAW, archive)):
        pytest.skip('no folder %s in QUAIL_PENN_RAW' % archive)
    convert = convert_all.convert if name in specs.EGGS else convert_all.convert_part
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        egg, trials, repeat_codes = convert(name, RAW)
        result = common.validate(egg, trials, repeat_codes)
    return name, egg, trials, repeat_codes, result


def test_counts_match_the_catalog(converted):
    name, egg, trials, repeat_codes, result = converted
    want = EXPECTED[name]
    assert egg.n_subjects == result['n_subjects'] == want['subjects']
    assert egg.n_lists == max(result['n_lists']) == want['max_lists']
    assert result['n_trials'] == len(trials)
    if want['trials'] is not None:
        assert len(trials) == want['trials']
    lengths = want['ll'] if isinstance(want['ll'], list) else [want['ll']]
    assert egg.list_length == max(lengths) and result['list_lengths'] == lengths
    assert egg.meta['n_subjects'] == want['subjects'] and egg.meta['list_length'] == want['ll']
    if want['intrusions'] is not None:
        assert result['n_intrusions'] == want['intrusions']
    if want['repeats'] is not None:
        assert result['n_repeats'] == want['repeats']


def test_accuracy_and_spc_match_the_raw_recall_codes(converted):
    name, egg, trials, repeat_codes, result = converted
    # computed here once more, straight from the raw codes, list by list (in
    # the order of the egg: subjects in order of first appearance)
    # (positions past the end of a shorter list are NaN in an egg of several list lengths)
    width = max(t['n_pos'] for t in trials)
    acc, spc = [], []
    for t in (t for sub in common.group_by_subject(trials)[1] for t in sub):
        hit = {x for x in t['raw'] if x > 0}
        acc.append(len(hit) / t['n_pos'])
        spc.append([(1.0 if p + 1 in hit else 0.0) if p < t['n_pos'] else np.nan
                    for p in range(width)])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got_acc = egg.analyze('accuracy').get_data().values.ravel()
        got_spc = egg.analyze('spc').get_data().values
    keep = ~np.isnan(got_acc)                      # rows of lists a subject does not have
    assert keep.sum() == len(trials)
    assert abs(got_acc[keep].mean() - np.mean(acc)) < 1e-9
    np.testing.assert_allclose(got_acc[keep], acc, atol=1e-9, rtol=0)
    np.testing.assert_allclose(got_spc[keep], np.array(spc), atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.nanmean(got_spc[keep], axis=0), np.nanmean(spc, axis=0),
                               atol=1e-9, rtol=0)
    assert abs(result['accuracy'] - np.mean(acc)) < 1e-9


def test_intrusions_and_repeats_match_the_raw_recall_codes(converted):
    name, egg, trials, repeat_codes, result = converted
    n_intr = sum(1 for t in trials for x in t['raw'] if x <= 0 and x not in repeat_codes)
    n_rep = sum(1 for t in trials for x in t['raw'] if x in repeat_codes)
    n_rep += sum(len(p) - len(set(p)) for p in ([x for x in t['raw'] if x > 0] for t in trials))
    # counted in the egg without quail's analyses: by recall_type, and by item
    cells = [[c for c in row if isinstance(c, dict) and 'recall_type' in c] for row in egg.rec.values]
    assert sum(1 for row in cells for c in row if c['recall_type'] != 'correct') == n_intr
    egg_rep = 0
    for row in cells:
        items = [c['item'] for c in row if c['recall_type'] == 'correct']
        egg_rep += len(items) - len(set(items))
    assert egg_rep == n_rep
    assert (result['n_intrusions'], result['n_repeats']) == (n_intr, n_rep)
    assert sum(len(row) for row in cells) == sum(len(t['raw']) for t in trials)


def test_meta_and_times(converted):
    name, egg, trials, repeat_codes, result = converted
    meta = egg.meta
    archive = (specs.EGGS.get(name) or specs.PARTS[name])[0]
    assert meta['name'] == name and meta['archive'] == archive
    for key in ('citation', 'source_url', 'wayback_timestamp', 'sha256'):
        assert meta[key] == ARCHIVES[archive][key]
    assert meta['converter_version'] == common.CONVERTER_VERSION
    assert meta['conversion_notes'] and all(isinstance(n, str) for n in meta['conversion_notes'])
    assert len(meta['subjects']) == egg.n_subjects == len(meta['lists'])
    assert [len(l) for l in meta['lists']] == result['n_lists']
    onsets = egg.get_rec_onsets()
    assert (onsets is not None) == EXPECTED[name]['times']
    if onsets is not None:
        values = onsets.values
        n_times = int((~np.isnan(values)).sum())
        assert n_times == result['n_responses'] - meta['time_checks']['responses_without_time']
        assert np.nanmax(values) < 400          # seconds, not milliseconds
        decreasing = sum(1 for row in values
                         if (np.diff(row[~np.isnan(row)]) < 0).any())
        assert decreasing == meta['time_checks']['lists_with_decreasing_time']


def test_egg_survives_save_and_load(converted, tmp_path):
    name, egg, trials, repeat_codes, result = converted
    path = str(tmp_path / (name + '.egg'))
    assert common.save_and_reload(egg, path) > 0
    back = quail.load_egg(path)
    assert (back.n_subjects, back.n_lists, back.list_length) == \
        (egg.n_subjects, egg.n_lists, egg.list_length)


ANALYSES = ['spc', 'pfr', 'lagcrp', 'accuracy']


def _compare_rows(got, want, what):
    """A row of the combined egg against the same row of a part.  Columns the part does
    not have (positions or lags past the end of its shorter lists) must be NaN."""
    got = got.astype(float)
    want = want.astype(float)
    np.testing.assert_allclose(got[want.index].values, want.values, atol=1e-12, rtol=0,
                               equal_nan=True, err_msg=what)
    extra = [k for k in got.index if k not in want.index]
    assert np.isnan(got[extra].values).all(), what


@pytest.mark.parametrize('study', sorted(specs.STUDIES))
def test_combined_egg_equals_its_parts(study):
    """The egg of a study gives, for each condition, the results of the egg of that
    condition alone (converted by the same code): grouped by meta['condition'] (all
    subjects of a condition, and every subject), and by meta['listgroup'] (every subject)."""
    if not RAW:
        pytest.skip('QUAIL_PENN_RAW is not set')
    archive = specs.EGGS[study][0]
    if not os.path.isdir(os.path.join(RAW, archive)):
        pytest.skip('no folder %s in QUAIL_PENN_RAW' % archive)
    parts = specs.STUDIES[study]['parts']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        egg, trials, repeat_codes = convert_all.convert(study, RAW)
        common.validate(egg, trials, repeat_codes)
        meta = egg.meta
        conditions = meta.get('condition')
        listgroups = meta.get('listgroup')
        assert (conditions is not None) == any(c is not None for _, c, _ in parts)
        assert (listgroups is not None) == any(g is not None for _, _, g in parts)
        if conditions is not None:
            assert len(conditions) == egg.n_subjects
        if listgroups is not None:
            assert len(listgroups) == egg.n_subjects
            assert all(len(row) == egg.n_lists for row in listgroups)
            assert [sum(x is not None for x in row) for row in listgroups] == \
                [len(l) for l in meta['lists']]
        # subject of the combined egg of (condition, subject label of the files)
        where = {(None if conditions is None else conditions[i], meta['subjects'][i]): i
                 for i in range(egg.n_subjects)}
        assert len(where) == egg.n_subjects
        everything = ['all'] * egg.n_lists

        # every part converted on its own, and the part of each list group label (a
        # label computed from the list info belongs to the part whose lists give it)
        alone_parts = {part: convert_all.convert_part(part, RAW) for part, _, _ in parts}
        label_part = {}
        for part, _, g in parts:
            if g is None:
                continue
            for t in alone_parts[part][1]:
                label = g(t['info']) if callable(g) else g
                assert label_part.setdefault(label, part) == part, label
        assert len(label_part) >= sum(g is not None for _, _, g in parts)

        def part_of(label):
            return None if label is None else label_part[label]

        by_subject = {}
        if listgroups is not None:
            nested = [[part_of(x) for x in row] for row in listgroups]
            for a in ANALYSES:
                by_subject[a] = egg.analyze(a, listgroup=nested).get_data()
        else:
            for a in ANALYSES:
                by_subject[a] = egg.analyze(a, listgroup=everything).get_data()
        by_condition = {}
        if conditions is not None and listgroups is None:
            for a in ANALYSES:
                by_condition[a] = egg.analyze(a, subjgroup=conditions,
                                              listgroup=everything).get_data()

        n_compared = 0
        for part, condition, group in parts:
            pegg = alone_parts[part][0]
            for a in ANALYSES:
                alone = pegg.analyze(a, listgroup=['all'] * pegg.n_lists).get_data()
                for j, label in enumerate(pegg.meta['subjects']):
                    i = where[(condition, label)]
                    lst = part if listgroups is not None else 'all'
                    _compare_rows(by_subject[a].loc[(i, lst)], alone.iloc[j],
                                  '%s %s subject %s' % (part, a, label))
                    n_compared += 1
                if a in by_condition:
                    pooled = pegg.analyze(a, subjgroup=['c'] * pegg.n_subjects,
                                          listgroup=['all'] * pegg.n_lists).get_data()
                    _compare_rows(by_condition[a].loc[(condition, 'all')], pooled.iloc[0],
                                  '%s %s condition %s' % (part, a, condition))
            # the same lists
            mine = [i for i in range(egg.n_subjects) if
                    (None if conditions is None else conditions[i]) == condition]
            assert sum(len(l) for l in pegg.meta['lists']) == sum(
                1 for i in mine for k, info in enumerate(meta['lists'][i])
                if listgroups is None or part_of(listgroups[i][k]) == part)
        assert n_compared > 0


def test_conversion_is_deterministic(tmp_path):
    """Two conversions of the same archive give the same file, byte for byte."""
    if not RAW or not os.path.isdir(os.path.join(RAW, 'MillEtal12a')):
        pytest.skip('QUAIL_PENN_RAW is not set or has no folder MillEtal12a')
    data = []
    for run in ('a', 'b'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            egg, trials, repeat_codes = convert_all.convert('MillEtal13', RAW)
        path = tmp_path / run / 'MillEtal13.egg'
        path.parent.mkdir()
        common.save_and_reload(egg, str(path))
        data.append(path.read_bytes())
    assert data[0] == data[1]
    # the time of the Wayback snapshot, not of the conversion
    assert egg.date_created == '2019-06-15T23:52:01Z'
    assert quail.load_egg(str(path)).date_created == '2019-06-15T23:52:01Z'


def test_fetch_archives_refuses_unsafe_members(tmp_path):
    import io
    import tarfile
    import fetch_archives
    from archives import ARCHIVES
    good = tmp_path / 'good.tgz'
    with tarfile.open(good, 'w:gz') as t:
        info = tarfile.TarInfo('folder/data.txt')
        info.size = 5
        t.addfile(info, io.BytesIO(b'hello'))
    assert fetch_archives.unpack(str(good), str(tmp_path / 'out')) == 1
    assert (tmp_path / 'out' / 'folder' / 'data.txt').read_bytes() == b'hello'
    for name in ('../evil.txt', '/abs.txt'):
        bad = tmp_path / 'bad.tgz'
        with tarfile.open(bad, 'w:gz') as t:
            info = tarfile.TarInfo(name)
            info.size = 1
            t.addfile(info, io.BytesIO(b'x'))
        with pytest.raises(ValueError, match='unsafe'):
            fetch_archives.unpack(str(bad), str(tmp_path / 'out2'))
        assert not (tmp_path / 'out2').exists()
    # every archive used by an egg is in archives.py, with a sha256
    assert set(fetch_archives.used_archives()) <= set(ARCHIVES)


def _study_lists(study):
    if not RAW or not os.path.isdir(os.path.join(RAW, specs.EGGS[study][0])):
        pytest.skip('QUAIL_PENN_RAW is not set or has no folder %s' % specs.EGGS[study][0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        egg, trials, repeat_codes = convert_all.convert(study, RAW)
    return egg


def test_howard1999_lists_are_in_the_order_they_were_run():
    """Howard & Kahana (1999), Exp. 1: immediate and delayed lists were randomized within
    participant, so in the egg (lists by session and trial number) the labels interleave."""
    egg = _study_lists('HowaKaha99')
    meta = egg.meta
    n_interleaved = 0
    for i, (lists, labels) in enumerate(zip(meta['lists'], meta['listgroup'])):
        keys = [(int(lst['session']), int(lst['trial'])) for lst in lists]
        assert keys == sorted(keys), meta['subjects'][i]
        labels = [x for x in labels if x is not None]
        assert len(labels) == len(lists)
        if meta['condition'][i] == 'exp1':
            assert set(labels) <= {'immediate', 'delayed'}
            assert all(lst['condition'] == x for lst, x in zip(lists, labels))
            # practice trials 1 and 2 are not in the archive
            assert min(k[1] for k in keys) >= 3
            switches = sum(a != b for a, b in zip(labels, labels[1:]))
            n_interleaved += switches > 1
        else:
            assert all(x == 'ipi%ds' % lst['ipi_s'] for lst, x in zip(lists, labels))
    # every Exp. 1 subject switches condition more than once (not all immediate, then all
    # delayed)
    assert n_interleaved == meta['condition'].count('exp1') == 62


def test_polyn2011_list_groups_are_the_trial_types_of_the_archive():
    """Polyn et al. (2011): three trial types (rec_task 1-3 of the archive)."""
    egg = _study_lists('PolyEtal11')
    want = {'uncategorized list, free recall': 'fr-uncategorized',
            'categorized list, free recall': 'fr-categorized',
            'categorized list, recall by category': 'cued'}
    counts = {}
    for lists, labels in zip(egg.meta['lists'], egg.meta['listgroup']):
        keys = [(int(lst['session']), int(lst['trial'])) for lst in lists]
        assert keys == sorted(keys)
        for lst, x in zip(lists, labels):
            assert x == want[lst['rec_task']]
            counts[x] = counts.get(x, 0) + 1
    assert set(counts) == set(want.values())


def test_howard1999_leaves_out_exactly_subject_109_trial_18():
    """The one documented exclusion: subject 109, trial 18 of Exp. 1, which is in both
    Immed.dat and Delay.dat with the same list and responses (condition unknown)."""
    if not RAW or not os.path.isdir(os.path.join(RAW, 'HowaKaha99')):
        pytest.skip('QUAIL_PENN_RAW is not set or has no folder HowaKaha99')
    for fname, loader in (('Immed.dat', tb.howard1999_exp1_immediate),
                          ('Delay.dat', tb.howard1999_exp1_delayed)):
        path = os.path.join(RAW, 'HowaKaha99', 'HowaKaha99', fname)
        blocks, _ = tb.parse_blocks(tb.read(path))
        in_file = sorted((int(b[0][0]), int(b[0][2])) for b in blocks)
        kept = sorted((t['subject'], t['info']['trial']) for t in loader(RAW)['trials'])
        assert in_file.count((109, 18)) == 1, fname
        missing = list(in_file)
        for k in kept:
            missing.remove(k)
        assert missing == [(109, 18)], fname
    egg = _study_lists('HowaKaha99')
    i = [k for k, (c, s) in enumerate(zip(egg.meta['condition'], egg.meta['subjects']))
         if c == 'exp1' and int(s) == 109]
    assert len(i) == 1
    assert 18 not in [int(lst['trial']) for lst in egg.meta['lists'][i[0]]]
    assert any('Subject 109, trial 18 was left out' in n for n in egg.meta['conversion_notes'])
