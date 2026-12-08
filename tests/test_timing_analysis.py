"""The response-time analyses: inter-response time by output transition
('irt') and conditional response latency by lag ('lagcrl').

All expected values are worked out by hand from the data below.

Both subjects are presented the same three lists of four items:
    list 0: a b c d      list 1: e f g h      list 2: i j k l

Subject 0
  list 0   recalls  a    b    x    d    b      (x: intrusion; 2nd b: repeat)
           onsets   1.0  2.5  3.0  5.0  9.0
           offsets  1.4  2.9  3.6  5.5  9.3
           onset-to-onset times:   1.5  0.5  2.0  4.0
           offset-to-onset times:  1.1  0.1  1.4  3.5
           counted transitions (both items correct and new): a->b, lag +1
           (b->x and x->d involve an intrusion, d->b a repeat)
  list 1   recalls  h    g    e
           onsets   0.5  1.5  4.5
           offsets  1.0  2.5  5.0
           onset-to-onset: 1.0  3.0      offset-to-onset: 0.5  2.0
           counted transitions: h->g (lag -1), g->e (lag -2)
  list 2   recalls  i    j    k
           onsets   0.0  1.0  4.0
           offsets  0.5  2.0  4.5
           onset-to-onset: 1.0  3.0      offset-to-onset: 0.5  2.0
           counted transitions: i->j (lag +1), j->k (lag +1)
Subject 1
  list 0   recalls  d    c
           onsets   2.0  2.5
           offsets  2.2  3.0
           onset-to-onset: 0.5           offset-to-onset: 0.3
           counted transitions: d->c (lag -1)
  list 1   no recalls
  list 2   recalls  i    k
           onsets   1.0  5.0
           offsets  1.5  5.5
           onset-to-onset: 4.0           offset-to-onset: 3.5
           counted transitions: i->k (lag +2)
"""
import numpy as np
import pandas as pd
import pytest

import quail
from quail.helpers import format2tidy

NAN = float('nan')
LISTS = [['a', 'b', 'c', 'd'], ['e', 'f', 'g', 'h'], ['i', 'j', 'k', 'l']]


def make_egg(offsets=True, **kwargs):
    pres = [[list(lst) for lst in LISTS] for _ in range(2)]
    rec = [[['a', 'b', 'x', 'd', 'b'], ['h', 'g', 'e'], ['i', 'j', 'k']],
           [['d', 'c'], [], ['i', 'k']]]
    onsets = [[[1.0, 2.5, 3.0, 5.0, 9.0], [0.5, 1.5, 4.5], [0.0, 1.0, 4.0]],
              [[2.0, 2.5], [], [1.0, 5.0]]]
    offs = [[[1.4, 2.9, 3.6, 5.5, 9.3], [1.0, 2.5, 5.0], [0.5, 2.0, 4.5]],
            [[2.2, 3.0], [], [1.5, 5.5]]]
    return quail.Egg(pres=pres, rec=rec, rec_onsets=onsets,
                     rec_offsets=offs if offsets else None, **kwargs)


def check(data, expected):
    np.testing.assert_allclose(data.values, np.array(expected, dtype=float),
                               rtol=0, atol=1e-12, equal_nan=True)


def lags(**values):
    """A lag-CRL row for lags -4..4 with the given values, e.g. lags(m1=0.5, p2=4)"""
    row = [NAN] * 9
    for key, value in values.items():
        lag = int(key[1:]) * (-1 if key[0] == 'm' else 1)
        row[lag + 4] = value
    return row


# irt -------------------------------------------------------------------------

def test_irt_per_list():
    res = quail.analyze(make_egg(), analysis='irt')
    assert isinstance(res, quail.FriedEgg)
    assert res.analysis == 'irt'
    assert res.list_length == 4 and res.n_lists == 3 and res.n_subjects == 2
    data = res.data
    # the longest recall list has 5 responses: 4 output transitions
    assert list(data.columns) == [1, 2, 3, 4]
    assert list(data.index.names) == ['Subject', 'List']
    assert list(data.index) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    check(data, [[1.5, 0.5, 2.0, 4.0],      # includes the intrusion and the repeat
                 [1.0, 3.0, NAN, NAN],
                 [1.0, 3.0, NAN, NAN],
                 [0.5, NAN, NAN, NAN],
                 [NAN, NAN, NAN, NAN],      # no recalls
                 [4.0, NAN, NAN, NAN]])


def test_irt_from_offset():
    data = quail.analyze(make_egg(), analysis='irt', irt_from='offset').data
    assert list(data.columns) == [1, 2, 3, 4]
    check(data, [[1.1, 0.1, 1.4, 3.5],
                 [0.5, 2.0, NAN, NAN],
                 [0.5, 2.0, NAN, NAN],
                 [0.3, NAN, NAN, NAN],
                 [NAN, NAN, NAN, NAN],
                 [3.5, NAN, NAN, NAN]])


def test_irt_averaged_over_lists():
    data = quail.analyze(make_egg(), analysis='irt', listgroup=['all'] * 3).data
    assert list(data.index) == [(0, 'all'), (1, 'all')]
    # subject 0: (1.5 + 1 + 1) / 3, (0.5 + 3 + 3) / 3, then list 0 alone
    # subject 1: (0.5 + 4) / 2 (the list without recalls is skipped)
    check(data, [[3.5 / 3, 6.5 / 3, 2.0, 4.0],
                 [2.25, NAN, NAN, NAN]])


def test_irt_grouping_stored_in_the_egg_and_names():
    egg = make_egg(listgroup=['early', 'late', 'late'], listname='Phase',
                   subjgroup=['g', 'g'], subjname='Group')
    data = egg.analyze('irt').data
    assert list(data.index.names) == ['Group', 'Phase']
    assert list(data.index) == [('g', 'early'), ('g', 'late')]
    # early: lists 0 of both subjects: (1.5 + 0.5) / 2, then subject 0 alone
    # late: lists 1 and 2 of both: (1 + 1 + 4) / 3 (one list has no recalls), (3 + 3) / 2
    check(data, [[1.0, 0.5, 2.0, 4.0],
                 [2.0, 3.0, NAN, NAN]])


def test_irt_per_subject_listgroup():
    data = quail.analyze(make_egg(), analysis='irt',
                         listgroup=[['x', 'x', 'y'], ['y', 'x', 'y']]).data
    assert list(data.index) == [(0, 'x'), (0, 'y'), (1, 'y'), (1, 'x')]
    check(data, [[1.25, 1.75, 2.0, 4.0],    # subject 0, lists 0 and 1
                 [1.0, 3.0, NAN, NAN],      # subject 0, list 2
                 [2.25, NAN, NAN, NAN],     # subject 1, lists 0 and 2
                 [NAN, NAN, NAN, NAN]])     # subject 1, list 1 (no recalls)


def test_irt_parallel_gives_the_same_result():
    egg = make_egg()
    serial = quail.analyze(egg, analysis='irt').data
    parallel = quail.analyze(egg, analysis='irt', parallel=True, n_jobs=2).data
    pd.testing.assert_frame_equal(serial, parallel)


def test_irt_unknown_time_gives_nan_for_its_transitions():
    egg = quail.Egg(pres=[[['a', 'b', 'c', 'd']]], rec=[[['a', 'b', 'c', 'd']]],
                    rec_onsets=[[[1.0, None, 4.0, 4.5]]])
    check(quail.analyze(egg, analysis='irt').data, [[NAN, NAN, 0.5]])


def test_irt_single_response_lists_have_no_columns():
    egg = quail.Egg(pres=[[['a', 'b']]], rec=[[['a']]], rec_onsets=[[[1.0]]])
    data = quail.analyze(egg, analysis='irt').data
    assert data.shape == (1, 0)


# lagcrl ----------------------------------------------------------------------

def test_lagcrl_per_list():
    res = quail.analyze(make_egg(), analysis='lagcrl')
    assert res.analysis == 'lagcrl'
    data = res.data
    assert list(data.columns) == list(range(-4, 5))
    assert list(data.index.names) == ['Subject', 'List']
    check(data, [lags(p1=1.5),              # a->b only
                 lags(m1=1.0, m2=3.0),      # h->g, g->e
                 lags(p1=2.0),              # i->j (1.0) and j->k (3.0): mean 2.0
                 lags(m1=0.5),              # d->c
                 lags(),                    # no recalls
                 lags(p2=4.0)])             # i->k


def test_lagcrl_from_offset():
    data = quail.analyze(make_egg(), analysis='lagcrl', irt_from='offset').data
    check(data, [lags(p1=1.1),
                 lags(m1=0.5, m2=2.0),
                 lags(p1=1.25),             # (0.5 + 2.0) / 2
                 lags(m1=0.3),
                 lags(),
                 lags(p2=3.5)])


def test_lagcrl_averages_lists_not_transitions():
    data = quail.analyze(make_egg(), analysis='lagcrl', listgroup=['all'] * 3).data
    # subject 0, lag +1: list 0 has 1.5 and list 2 has mean 2.0 -> 1.75 (pooling
    # the three transitions would give (1.5 + 1 + 3) / 3 = 1.83)
    check(data, [lags(m2=3.0, m1=1.0, p1=1.75),
                 lags(m1=0.5, p2=4.0)])
    data = quail.analyze(make_egg(), analysis='lagcrl', listgroup=['all'] * 3,
                         subjgroup=['g', 'g']).data
    assert list(data.index) == [('g', 'all')]
    # lag -1: lists (0, 1) and (1, 0): (1.0 + 0.5) / 2
    check(data, [lags(m2=3.0, m1=0.75, p1=1.75, p2=4.0)])


def test_lagcrl_ts():
    data = quail.analyze(make_egg(), analysis='lagcrl', ts=2).data
    assert list(data.columns) == [-2, -1, 0, 1, 2]
    check(data, [[NAN, NAN, NAN, 1.5, NAN],
                 [3.0, 1.0, NAN, NAN, NAN],
                 [NAN, NAN, NAN, 2.0, NAN],
                 [NAN, 0.5, NAN, NAN, NAN],
                 [NAN] * 5,
                 [NAN, NAN, NAN, NAN, 4.0]])
    data = quail.analyze(make_egg(), analysis='lagcrl', ts=1).data
    assert list(data.columns) == [-1, 0, 1]
    for bad in [5, -1, 1.5]:
        with pytest.raises(ValueError, match='ts must be an integer between 1 and'):
            quail.analyze(make_egg(), analysis='lagcrl', ts=bad)


def test_lagcrl_unknown_time_does_not_count():
    # a->b (lag +1) has no time; c->d (lag +1) takes 0.5 s; b->c (lag +1) has no time
    egg = quail.Egg(pres=[[['a', 'b', 'c', 'd']]], rec=[[['a', 'b', 'c', 'd']]],
                    rec_onsets=[[[1.0, None, 4.0, 4.5]]])
    check(quail.analyze(egg, analysis='lagcrl').data, [lags(p1=0.5)])


def test_lagcrl_counts_the_transitions_lagcrp_counts():
    """For every list, the lags that have a latency are exactly the lags
    that have a nonzero lag-CRP."""
    rng = np.random.RandomState(4)
    items = [str(i) for i in range(8)]
    pres, rec, onsets = [], [], []
    for _ in range(40):
        pres.append(list(items))
        n = rng.randint(0, 11)
        # recalls drawn with replacement (repeats) from the list plus two
        # words that were not presented (intrusions)
        rec.append([str(x) for x in rng.choice(items + ['X', 'Y'], size=n)])
        onsets.append(list(np.cumsum(rng.uniform(0.2, 3.0, size=n))))
    egg = quail.Egg(pres=[pres], rec=[rec], rec_onsets=[onsets])
    crl = quail.analyze(egg, analysis='lagcrl').data
    crp = quail.analyze(egg, analysis='lagcrp').data
    assert list(crl.columns) == list(crp.columns)
    assert crl.index.equals(crp.index)
    np.testing.assert_array_equal(np.isfinite(crl.values), crp.values > 0)
    assert np.isfinite(crl.values).sum() > 40
    # every latency is one of (or a mean of) that list's inter-response times
    for (_, lst), row in crl.iterrows():
        finite = row.values[np.isfinite(row.values)]
        if len(finite):
            gaps = np.diff(onsets[lst])
            assert finite.min() >= gaps.min() - 1e-9 and finite.max() <= gaps.max() + 1e-9


def test_lists_of_unequal_length():
    # list 1 has only two items (it is padded); its transition is b2->a2, lag -1
    egg = quail.Egg(pres=[[['a', 'b', 'c'], ['a2', 'b2']]],
                    rec=[[['a', 'c'], ['b2', 'a2', 'zz']]],
                    rec_onsets=[[[0.5, 2.5], [1.0, 1.25, 6.0]]])
    crl = quail.analyze(egg, analysis='lagcrl').data
    assert list(crl.columns) == [-3, -2, -1, 0, 1, 2, 3]
    check(crl, [[NAN, NAN, NAN, NAN, NAN, 2.0, NAN],
                [NAN, NAN, 0.25, NAN, NAN, NAN, NAN]])
    irt = quail.analyze(egg, analysis='irt').data
    check(irt, [[2.0, NAN], [0.25, 4.75]])


# errors ----------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ['irt', 'lagcrl'])
def test_errors(analysis):
    plain = quail.Egg(pres=[[['a', 'b', 'c']]], rec=[[['a', 'c']]])
    with pytest.raises(ValueError, match='no recall times'):
        quail.analyze(plain, analysis=analysis)
    onsets_only = make_egg(offsets=False)
    quail.analyze(onsets_only, analysis=analysis)
    with pytest.raises(ValueError, match="irt_from='offset' needs recall offset times"):
        quail.analyze(onsets_only, analysis=analysis, irt_from='offset')
    with pytest.raises(ValueError, match="irt_from must be 'onset' or 'offset'"):
        quail.analyze(make_egg(), analysis=analysis, irt_from='middle')
    for match in ['best', 'smooth']:
        with pytest.raises(NotImplementedError, match="match='exact'"):
            quail.analyze(make_egg(), analysis=analysis, match=match)


def test_unknown_analysis_message_names_the_new_analyses():
    with pytest.raises(ValueError, match='irt, lagcrl'):
        quail.analyze(make_egg(), analysis='latency')


# tidy format (what a plotting function gets) -----------------------------------

def test_format2tidy_irt():
    res = quail.analyze(make_egg(), analysis='irt')
    tidy = format2tidy(res.data, 'Subject', 'List', [0, 1], analysis='irt')
    assert list(tidy.columns) == ['Subject', 'List', 'Inter-response time (s)',
                                  'Output transition']
    assert len(tidy) == 6 * 4
    assert tidy['Output transition'].tolist() == [1, 2, 3, 4] * 6
    first = tidy[(tidy['Subject'] == 0) & (tidy['List'] == 0)]
    assert first['Inter-response time (s)'].tolist() == [1.5, 0.5, 2.0, 4.0]
    one = tidy[(tidy['Subject'] == 1) & (tidy['List'] == 2) & (tidy['Output transition'] == 1)]
    assert one['Inter-response time (s)'].tolist() == [4.0]


def test_format2tidy_lagcrl():
    res = quail.analyze(make_egg(), analysis='lagcrl')
    tidy = format2tidy(res.data, 'Subject', 'List', [0, 1], analysis='lagcrl')
    assert list(tidy.columns) == ['Subject', 'List', 'Inter-response time (s)', 'Position']
    assert tidy['Position'].tolist() == list(range(-4, 5)) * 6
    hit = tidy[(tidy['Subject'] == 0) & (tidy['List'] == 1) & (tidy['Position'] == -2)]
    assert hit['Inter-response time (s)'].tolist() == [3.0]
    # the same layout as lagcrp, apart from the name of the value column
    crp = format2tidy(quail.analyze(make_egg(), analysis='lagcrp').data, 'Subject',
                      'List', [0, 1], analysis='lagcrp')
    assert tidy['Position'].tolist() == crp['Position'].tolist()
    assert tidy['Subject'].tolist() == crp['Subject'].tolist()


def test_fried_egg_round_trip(tmp_path):
    for analysis in ['irt', 'lagcrl']:
        res = quail.analyze(make_egg(), analysis=analysis)
        path = str(tmp_path / (analysis + '.fegg'))
        res.save(path)
        loaded = quail.load(path)
        assert loaded.analysis == analysis
        pd.testing.assert_frame_equal(loaded.data, res.data)
