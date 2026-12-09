"""Recall and presentation times in eggs: construction, validation, and
everything that copies, reshapes, saves or loads an egg."""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

import quail
from quail.helpers import df2list

# two subjects, two lists of three items each; recall lists of unequal length
PRES = [[['a', 'b', 'c'], ['d', 'e', 'f']],
        [['g', 'h', 'i'], ['j', 'k', 'l']]]
REC = [[['b', 'a'], ['f', 'x', 'd']],
       [['i'], ['k', 'j']]]
REC_ON = [[[1.0, 2.5], [0.5, 1.5, 4.0]],
          [[3.0], [2.0, 2.2]]]
REC_OFF = [[[1.4, 3.0], [0.9, 2.0, 4.5]],
           [[3.5], [2.1, 2.9]]]
PRES_ON = [[[0.0, 2.0, 4.0], [0.0, 2.0, 4.0]],
           [[0.0, 2.5, 5.0], [0.0, 2.5, 5.0]]]
PRES_OFF = [[[1.0, 3.0, 5.0], [1.0, 3.0, 5.0]],
            [[1.5, 4.0, 6.5], [1.5, 4.0, 6.5]]]
NAN = float('nan')


def copy(nested):
    return [[list(lst) for lst in sub] for sub in nested]


def timed_egg(**kwargs):
    opts = dict(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON),
                rec_offsets=copy(REC_OFF), pres_onsets=copy(PRES_ON),
                pres_offsets=copy(PRES_OFF))
    opts.update(kwargs)
    return quail.Egg(**opts)


def same(df, expected):
    """df equals the expected rows (NaN == NaN)"""
    np.testing.assert_array_equal(df.values, np.array(expected, dtype=float))


EXPECTED_REC_ON = [[1.0, 2.5, NAN], [0.5, 1.5, 4.0], [3.0, NAN, NAN], [2.0, 2.2, NAN]]
EXPECTED_REC_OFF = [[1.4, 3.0, NAN], [0.9, 2.0, 4.5], [3.5, NAN, NAN], [2.1, 2.9, NAN]]


# construction ----------------------------------------------------------------

def test_times_are_float_frames_shaped_like_rec_and_pres():
    egg = timed_egg()
    for times, like in [(egg.rec_onsets, egg.rec), (egg.rec_offsets, egg.rec),
                        (egg.pres_onsets, egg.pres), (egg.pres_offsets, egg.pres)]:
        assert isinstance(times, pd.DataFrame)
        assert times.index.equals(like.index)
        assert times.columns.equals(like.columns)
        assert all(dtype == float for dtype in times.dtypes)
    same(egg.rec_onsets, EXPECTED_REC_ON)
    same(egg.rec_offsets, EXPECTED_REC_OFF)
    same(egg.pres_onsets, PRES_ON[0] + PRES_ON[1])
    same(egg.pres_offsets, PRES_OFF[0] + PRES_OFF[1])


def test_accessors_return_the_frames():
    egg = timed_egg()
    assert egg.get_rec_onsets() is egg.rec_onsets
    assert egg.get_rec_offsets() is egg.rec_offsets
    assert egg.get_pres_onsets() is egg.pres_onsets
    assert egg.get_pres_offsets() is egg.pres_offsets


def test_no_times_by_default():
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC))
    assert egg.rec_onsets is None and egg.rec_offsets is None
    assert egg.pres_onsets is None and egg.pres_offsets is None
    assert egg.get_rec_onsets() is None and egg.get_rec_offsets() is None
    assert egg.get_pres_onsets() is None and egg.get_pres_offsets() is None


def test_onsets_without_offsets():
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON))
    same(egg.rec_onsets, EXPECTED_REC_ON)
    assert egg.rec_offsets is None and egg.pres_onsets is None


def test_single_subject_given_as_lists_of_items():
    egg = quail.Egg(pres=copy(PRES[:1])[0], rec=copy(REC[:1])[0],
                    rec_onsets=copy(REC_ON[:1])[0], pres_onsets=copy(PRES_ON[:1])[0])
    assert egg.n_subjects == 1
    same(egg.rec_onsets, EXPECTED_REC_ON[:2])
    same(egg.pres_onsets, PRES_ON[0])


def test_unknown_times_can_be_none_or_nan():
    on = copy(REC_ON)
    on[0][0][1] = None
    on[0][1][0] = NAN
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)
    same(egg.rec_onsets, [[1.0, NAN, NAN], [NAN, 1.5, 4.0], [3.0, NAN, NAN], [2.0, 2.2, NAN]])


def test_onsets_need_not_increase():
    on = copy(REC_ON)
    on[0][1] = [4.0, 1.5, 0.5]
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)
    assert egg.rec_onsets.iloc[1].tolist() == [4.0, 1.5, 0.5]


def test_numpy_times():
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC),
                    pres_onsets=np.array(PRES_ON), pres_offsets=np.array(PRES_OFF))
    same(egg.pres_onsets, PRES_ON[0] + PRES_ON[1])


def test_dataframe_construction_path():
    """Eggs built from DataFrames (the constructor's other branch)"""
    source = timed_egg()
    egg = quail.Egg(pres=source.pres, rec=source.rec,
                    rec_onsets=source.rec_onsets, rec_offsets=source.rec_offsets,
                    pres_onsets=source.pres_onsets, pres_offsets=source.pres_offsets)
    same(egg.rec_onsets, EXPECTED_REC_ON)
    same(egg.rec_offsets, EXPECTED_REC_OFF)
    same(egg.pres_onsets, PRES_ON[0] + PRES_ON[1])
    same(egg.pres_offsets, PRES_OFF[0] + PRES_OFF[1])
    assert egg.rec_onsets.index.equals(egg.rec.index)

    # nested lists of times with DataFrames of items, and the reverse
    egg = quail.Egg(pres=source.pres, rec=source.rec, rec_onsets=copy(REC_ON))
    same(egg.rec_onsets, EXPECTED_REC_ON)
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=source.rec_onsets)
    same(egg.rec_onsets, EXPECTED_REC_ON)

    # without times
    egg = quail.Egg(pres=source.pres, rec=source.rec)
    assert egg.rec_onsets is None and egg.pres_offsets is None


def test_recmat_construction_with_times():
    egg = quail.Egg(recmat=[[[2, 0, None], [1, None, None]]], list_length=3,
                    rec_onsets=[[[0.5, 1.5], [2.0]]])
    same(egg.rec_onsets, [[0.5, 1.5], [2.0, NAN]])


# validation ------------------------------------------------------------------

def test_too_few_times_for_a_list():
    on = copy(REC_ON)
    on[0][1] = [0.5, 1.5]          # three items were recalled
    with pytest.raises(ValueError, match='rec_onsets has 2 time.*3 recalled'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)


def test_too_many_times_for_a_list():
    on = copy(REC_ON)
    on[1][0] = [3.0, 4.0]          # one item was recalled
    with pytest.raises(ValueError, match='rec_onsets has more times'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)


def test_wrong_number_of_subjects_or_lists():
    with pytest.raises(ValueError, match='rec_onsets has times for 1 subject'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON[:1]))
    on = copy(REC_ON)
    on[0].append([1.0])
    with pytest.raises(ValueError, match='rec_onsets has times for 3 lists'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)
    with pytest.raises(ValueError, match='pres_onsets has 2 time.*3 presented'):
        quail.Egg(pres=copy(PRES), rec=copy(REC),
                  pres_onsets=[[[0.0, 1.0], [0.0, 1.0, 2.0]], copy(PRES_ON)[1]])


def test_times_must_be_numbers():
    on = copy(REC_ON)
    on[0][0][0] = 'early'
    with pytest.raises(ValueError, match='rec_onsets must hold numbers'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=on)


def test_offset_before_onset():
    off = copy(REC_OFF)
    off[0][1][1] = 1.0             # onset is 1.5
    with pytest.raises(ValueError, match='rec_offsets must not be earlier'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON), rec_offsets=off)
    off = copy(PRES_OFF)
    off[1][1][2] = 4.0             # onset is 5.0
    with pytest.raises(ValueError, match='pres_offsets must not be earlier'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), pres_onsets=copy(PRES_ON), pres_offsets=off)
    # equal is allowed
    off = copy(REC_OFF)
    off[0][0][0] = 1.0
    quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON), rec_offsets=off)


def test_offsets_without_onsets():
    with pytest.raises(ValueError, match='rec_offsets were given without rec_onsets'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), rec_offsets=copy(REC_OFF))
    with pytest.raises(ValueError, match='pres_offsets were given without pres_onsets'):
        quail.Egg(pres=copy(PRES), rec=copy(REC), pres_offsets=copy(PRES_OFF))


def test_dataframe_times_with_wrong_index():
    source = timed_egg()
    wrong = source.rec_onsets.iloc[:3]
    with pytest.raises(ValueError, match='rec_onsets must have the same'):
        quail.Egg(pres=source.pres, rec=source.rec, rec_onsets=wrong)


# crack -----------------------------------------------------------------------

def test_crack_subjects_and_lists():
    egg = timed_egg()
    one = egg.crack(subjects=[1])
    assert one.n_subjects == 1
    same(one.rec_onsets, [[3.0, NAN, NAN], [2.0, 2.2, NAN]])
    same(one.rec_offsets, [[3.5, NAN, NAN], [2.1, 2.9, NAN]])
    same(one.pres_onsets, PRES_ON[1])
    same(one.pres_offsets, PRES_OFF[1])
    assert one.rec_onsets.index.equals(one.rec.index)

    lst = quail.crack_egg(egg, lists=[1])
    same(lst.rec_onsets, [[0.5, 1.5, 4.0], [2.0, 2.2, NAN]])
    same(lst.pres_offsets, [PRES_OFF[0][1], PRES_OFF[1][1]])
    assert lst.rec_onsets.index.equals(lst.rec.index)

    cell = egg.crack(subjects=[0], lists=[0])
    same(cell.rec_onsets, [[1.0, 2.5, NAN]])
    assert cell.get_rec_items().values.tolist()[0][:2] == ['b', 'a']

    whole = egg.crack()
    same(whole.rec_onsets, EXPECTED_REC_ON)
    same(whole.rec_offsets, EXPECTED_REC_OFF)


def test_crack_without_times():
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC)).crack(subjects=[0])
    assert egg.rec_onsets is None and egg.pres_onsets is None


# stack -----------------------------------------------------------------------

def test_stack_eggs_with_times():
    a = timed_egg().crack(subjects=[0])
    b = timed_egg().crack(subjects=[1])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        stacked = quail.stack_eggs([a, b])
    assert stacked.n_subjects == 2
    same(stacked.rec_onsets, EXPECTED_REC_ON)
    same(stacked.rec_offsets, EXPECTED_REC_OFF)
    same(stacked.pres_onsets, PRES_ON[0] + PRES_ON[1])
    same(stacked.pres_offsets, PRES_OFF[0] + PRES_OFF[1])
    assert stacked.get_rec_items().iloc[1].tolist() == ['f', 'x', 'd']


def test_stack_eggs_when_only_some_have_times():
    timed = quail.Egg(pres=copy(PRES[:1]), rec=copy(REC[:1]), rec_onsets=copy(REC_ON[:1]))
    plain = quail.Egg(pres=copy(PRES[1:]), rec=copy(REC[1:]))
    with pytest.warns(UserWarning, match='Only some of the stacked eggs have rec_onsets'):
        stacked = quail.stack_eggs([timed, plain])
    same(stacked.rec_onsets, [[1.0, 2.5, NAN], [0.5, 1.5, 4.0], [NAN] * 3, [NAN] * 3])
    assert stacked.rec_offsets is None and stacked.pres_onsets is None
    assert stacked.get_rec_items().iloc[3].tolist()[:2] == ['k', 'j']

    with pytest.warns(UserWarning, match='rec_onsets'):
        stacked = quail.stack_eggs([plain, timed])
    same(stacked.rec_onsets, [[NAN] * 3, [NAN] * 3, [1.0, 2.5, NAN], [0.5, 1.5, 4.0]])


def test_stack_eggs_without_times():
    plain = quail.Egg(pres=copy(PRES[1:]), rec=copy(REC[1:]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        stacked = quail.stack_eggs([plain, plain])
    assert stacked.rec_onsets is None and stacked.pres_onsets is None


# save / load -----------------------------------------------------------------

@pytest.mark.parametrize('update', [True, False])
def test_save_load_round_trip(tmp_path, update):
    egg = timed_egg()
    path = str(tmp_path / 'timed.egg')
    egg.save(path)
    for loaded in (quail.load_egg(path, update=update), quail.load(path, update=update)):
        same(loaded.rec_onsets, EXPECTED_REC_ON)
        same(loaded.rec_offsets, EXPECTED_REC_OFF)
        same(loaded.pres_onsets, PRES_ON[0] + PRES_ON[1])
        same(loaded.pres_offsets, PRES_OFF[0] + PRES_OFF[1])
        assert loaded.rec_onsets.index.equals(loaded.rec.index)
        assert loaded.get_rec_items().equals(egg.get_rec_items())


def test_save_load_round_trip_with_some_times(tmp_path):
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON))
    path = str(tmp_path / 'onsets.egg')
    egg.save(path)
    loaded = quail.load_egg(path)
    same(loaded.rec_onsets, EXPECTED_REC_ON)
    assert loaded.rec_offsets is None and loaded.pres_onsets is None


@pytest.mark.parametrize('update', [True, False])
def test_files_saved_before_times_existed_load_with_none(tmp_path, update):
    """An egg file as written by earlier versions: a dictionary without the
    four time keys."""
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC))
    old = {'pres': df2list(egg.pres), 'rec': df2list(egg.rec),
           'dist_funcs': egg.dist_funcs, 'subjgroup': None, 'subjname': 'Subject',
           'listgroup': None, 'listname': 'List', 'date_created': egg.date_created,
           'meta': {}}
    path = str(tmp_path / 'old.egg')
    joblib.dump(old, path, compress='zlib')
    loaded = quail.load_egg(path, update=update)
    assert loaded.rec_onsets is None and loaded.rec_offsets is None
    assert loaded.pres_onsets is None and loaded.pres_offsets is None
    assert loaded.get_rec_items().iloc[1].tolist() == ['f', 'x', 'd']
    assert loaded.analyze('accuracy').data.shape == (4, 1)


def test_egg_object_without_time_attributes_still_works():
    """An Egg pickled whole by an earlier version has no time attributes."""
    egg = quail.Egg(pres=copy(PRES), rec=copy(REC))
    for name in ['rec_onsets', 'rec_offsets', 'pres_onsets', 'pres_offsets']:
        delattr(egg, name)
    assert egg.get_rec_onsets() is None and egg.get_pres_offsets() is None
    cracked = egg.crack(subjects=[0])
    assert cracked.rec_onsets is None
    assert 'rec_onsets' not in egg.to_dict()
    stacked = quail.stack_eggs([egg, egg])
    assert stacked.rec_onsets is None


def test_bundled_example_eggs_load_without_times():
    egg = quail.load_example_data()
    assert egg.rec_onsets is None and egg.pres_onsets is None


# to_dict / to_json / df2list / info --------------------------------------------

def test_to_dict_and_to_json():
    egg = timed_egg()
    d = egg.to_dict()
    assert set(d) == {'pres', 'rec', 'rec_onsets', 'rec_offsets', 'pres_onsets', 'pres_offsets'}
    assert d['rec_onsets'][1] == {0: 0.5, 1: 1.5, 2: 4.0}
    assert d['pres_offsets'][2] == {0: 1.5, 1: 4.0, 2: 6.5}
    assert d['rec_onsets'][0][0] == 1.0 and np.isnan(d['rec_onsets'][0][2])

    j = egg.to_json()
    assert set(j) == set(d)
    assert json.loads(j['rec_onsets'])[0] == {'0': 1.0, '1': 2.5, '2': None}
    assert json.loads(j['rec_offsets'])[1] == {'0': 0.9, '1': 2.0, '2': 4.5}

    plain = quail.Egg(pres=copy(PRES), rec=copy(REC))
    assert set(plain.to_dict()) == {'pres', 'rec'}
    assert set(plain.to_json()) == {'pres', 'rec'}


def test_df2list_of_times():
    egg = timed_egg()
    as_list = quail.df2list(egg.rec_onsets)
    assert as_list[0][1] == [0.5, 1.5, 4.0]
    assert as_list[1][0][0] == 3.0 and np.isnan(as_list[1][0][1])
    rebuilt = quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=as_list)
    same(rebuilt.rec_onsets, EXPECTED_REC_ON)


def test_info_says_which_times_are_present(capsys):
    timed_egg().info()
    assert 'Recall times: onsets and offsets; presentation times: onsets and offsets' \
        in capsys.readouterr().out
    quail.Egg(pres=copy(PRES), rec=copy(REC), rec_onsets=copy(REC_ON)).info()
    assert 'Recall times: onsets; presentation times: no' in capsys.readouterr().out
    quail.Egg(pres=copy(PRES), rec=copy(REC)).info()
    assert 'Recall times: no; presentation times: no' in capsys.readouterr().out


def test_times_do_not_change_other_analyses():
    timed = timed_egg()
    plain = quail.Egg(pres=copy(PRES), rec=copy(REC))
    for analysis in ['accuracy', 'spc', 'pfr', 'lagcrp', 'temporal']:
        a = timed.analyze(analysis).data
        b = plain.analyze(analysis).data
        pd.testing.assert_frame_equal(a, b)
