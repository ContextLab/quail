"""The chunks the analyses work on are built without the Egg constructor
(issue #66) and must be what Egg.crack gives"""
import numpy as np
import pandas as pd
import pytest

import quail
from quail import Egg
from quail.helpers import chunk_egg, crack_egg, TIME_FIELDS
from tests.conftest import murdock_subset


def assert_same_egg(a, b):
    pd.testing.assert_frame_equal(a.pres, b.pres)
    pd.testing.assert_frame_equal(a.rec, b.rec)
    assert a.pres.index.names == b.pres.index.names == ['Subject', 'List']
    for name in ['dist_funcs', 'feature_names', 'subjgroup', 'subjname',
                 'listgroup', 'listname', 'n_subjects', 'n_lists',
                 'list_length', 'meta']:
        assert getattr(a, name) == getattr(b, name), name
    for name in TIME_FIELDS:
        ta, tb = getattr(a, name), getattr(b, name)
        assert (ta is None) == (tb is None), name
        if ta is not None:
            pd.testing.assert_frame_equal(ta, tb)


@pytest.mark.parametrize('dataset', ['automatic', 'naturalistic', 'murdock'])
def test_chunk_equals_crack_on_example_data(dataset):
    # 'murdock': the test subset of the hosted Murdock (1962) dataset 'Murd62a'
    # (two subjects of each of its six conditions; lists of 10 to 40 words)
    egg = (murdock_subset() if dataset == 'murdock'
           else quail.load_example_data(dataset))
    subjects = egg.pres.index.levels[0].tolist()
    lists = egg.pres.index.levels[1].tolist()
    picks = [([subjects[0]], [lists[0]]), ([subjects[-1]], lists[-3:]),
             (subjects[1:4], lists[:1]), (subjects[:2], lists)]
    for subj, lst in picks:
        assert_same_egg(chunk_egg(egg, subj, lst), crack_egg(egg, subj, lst))


def test_chunk_keeps_groups_times_and_meta():
    pres = [[['a', 'b', 'c'], ['d', 'e', 'f']], [['a', 'b', 'c'], ['d', 'e', 'f']]]
    rec = [[['b', 'a'], ['f']], [['c'], ['e', 'd', 'f']]]
    on = [[[1., 2.], [1.5]], [[.5], [1., 2., 4.]]]
    off = [[[1.5, 2.5], [2.]], [[.75], [1.5, 2.5, 4.5]]]
    egg = Egg(pres=pres, rec=rec, rec_onsets=on, rec_offsets=off,
              listgroup=[['x', 'y'], ['y', 'x']], subjgroup=['g1', 'g2'],
              subjname='Person', listname='Block', meta={'study': 1},
              dist_funcs={'temporal': 'cityblock'})
    for subj, lst in [([1], [1]), ([0, 1], [0]), ([1], [0, 1]), ([0, 1], [0, 1])]:
        chunk = chunk_egg(egg, subj, lst)
        assert_same_egg(chunk, crack_egg(egg, subj, lst))
    chunk = chunk_egg(egg, [1], [1])
    assert chunk.listgroup == [['x']] and chunk.subjgroup == ['g2']
    assert chunk.rec_onsets.values.tolist() == [[1., 2., 4.]]
    assert chunk.get_rec_items().values.tolist() == [['e', 'd', 'f']]
    assert chunk.pres.index.tolist() == [(0, 0)]
    # a chunk is an Egg that can be analyzed, cracked and saved
    assert isinstance(chunk, Egg)
    assert chunk.analyze('accuracy').data.values.tolist() == [[1.0]]
    assert chunk.crack().n_lists == 1


def test_chunk_falls_back_for_irregular_eggs():
    # an egg made from DataFrames has no 'temporal' key in its cells: crack
    # (the Egg constructor) adds it, so chunk_egg must hand over to crack
    index = pd.MultiIndex.from_product([[0, 1], [0, 1]], names=['Subject', 'List'])
    cells = lambda words: [{'item': w} for w in words]
    pres = pd.DataFrame([cells('abc'), cells('def'), cells('abc'), cells('def')], index=index)
    rec = pd.DataFrame([cells('ba'), cells('fd'), cells('cb'), cells('ed')], index=index)
    egg = Egg(pres=pres, rec=rec)
    chunk = chunk_egg(egg, [1], [0])
    assert 'temporal' in chunk.dist_funcs
    assert chunk.get_rec_items().values.tolist() == [['c', 'b']]
    acc = egg.analyze('accuracy').data.values[:, 0].tolist()
    assert acc == pytest.approx([2 / 3] * 4)
    fp = egg.analyze('temporal').data
    assert fp.shape == (4, 1) and np.isfinite(fp.values).all()
    # labels that are not in the egg
    with pytest.raises(Exception):
        chunk_egg(egg, [7], [0])


def test_analysis_results_unchanged_by_chunking():
    # the analyses, computed chunk by chunk through Egg.crack
    egg = quail.load_example_data('automatic').crack(subjects=[0, 1, 2])
    from quail.analysis.spc import spc_helper
    from quail.analysis.lagcrp import lagcrp_helper
    from quail.analysis.clustering import fingerprint_helper
    spc = egg.analyze('spc').data.values
    crp = egg.analyze('lagcrp').data.values
    fp = egg.analyze('fingerprint').data.values
    row = 0
    for subj in range(3):
        for lst in range(8):
            cracked = egg.crack(subjects=[subj], lists=[lst])
            np.testing.assert_array_equal(spc[row], spc_helper(cracked, features=egg.feature_names))
            np.testing.assert_array_equal(crp[row], lagcrp_helper(cracked, features=egg.feature_names))
            np.testing.assert_array_equal(fp[row], fingerprint_helper(cracked, features=egg.feature_names))
            row += 1
