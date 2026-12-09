"""
Eggs saved by quail 0.2.x under Python 2 with the `future` package, whose
strings are pickles of `future.types.newstr`

tests/data/legacy/frfr_newstr.egg is a real excerpt of such a file: two
subjects and two lists of exp2.egg of the FRFR experiments (Manning et al.,
2023, PsyArXiv, doi:10.31234/osf.io/erzfp), made by
scripts/make_frfr_legacy_fixture.py, which copies the HDF5 groups and
attributes unchanged (see its docstring for the origin of the file).
"""
import os
import pickle

import pytest

import quail
from quail import legacy

pytest.importorskip('h5py')

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                       'legacy', 'frfr_newstr.egg')

# the presented words of the excerpt (subjects 0 and 1, lists 0 and 1 of
# exp2.egg), as quail.load_egg reads them from the whole file
PRESENTED = [
    ['MOUSE', 'KIWI', 'WINDOW', 'HALL', 'TANGELO', 'GIRAFFE', 'SPATULA', 'GLASS',
     'GUAVA', 'REFRIGERATOR', 'HORSE', 'CORRIDOR', 'COW', 'POT', 'DOOR', 'STRAWBERRY'],
    ['RUTABAGA', 'RABBIT', 'TERMITE', 'ALASKA', 'WASP', 'RHINOCEROS', 'CHRYSALIS',
     'OKRA', 'PENNSYLVANIA', 'FOX', 'GINGER', 'BEETLE', 'PUMPKIN', 'OHIO', 'LLAMA', 'TEXAS'],
    ['PANTS', 'GIRDLE', 'UNDERWEAR', 'DRESS', 'FORK', 'SKILLET', 'KNIFE', 'TOASTER',
     'ARIZONA', 'MONTANA', 'UTAH', 'MAINE', 'LILY', 'NARCISSUS', 'SUNFLOWER', 'DAISY'],
    ['ANTELOPE', 'RACOON', 'MOOSE', 'MONKEY', 'TOOTH', 'RIB', 'PANCREAS', 'TONGUE',
     'IOWA', 'FLORIDA', 'KANSAS', 'MICHIGAN', 'LEMON', 'POMEGRANATE', 'CLEMENTINE', 'PEAR'],
]
RECALLED = [
    ['KIWI', 'WINDOW', 'HALL', 'SPATULA', 'GLASS', 'HORSE', 'STRAWBERRY', 'DOOR'],
    ['RUTABAGA', 'ALASKA', 'WASP', 'TERMITE', 'OHIO', 'PENNSYLVANIA', 'GIRAFFE', 'GINGER'],
    ['PANTS', 'UNDERWEAR', 'DRESS', 'GIRDLE', 'SKILLET', 'TOASTER', 'KNIFE', 'FORK',
     'ARIZONA', 'UTAH', 'MONTANA', 'DAISY', 'LILY', 'SUNFLOWER', 'NARCISSUS'],
    ['DISH', 'MONKEY', 'ANTELOPE', 'TOOTH', 'RIB', 'PANCREAS', 'MICHIGAN', 'IOWA',
     'LEMON', 'CARPET', 'REMNANTS', 'CLEMENTINE', 'PANCREAS'],
]


def test_fixture_holds_newstr_pickles():
    import h5py
    with h5py.File(FIXTURE, 'r') as f:
        raw = bytes(f['pres/i0/i0/i0'].attrs['item'])
    assert b'future.types.newstr' in raw and b'copy_reg\n_reconstructor' in raw


def test_newstr_egg_loads():
    egg = quail.load_egg(FIXTURE)
    assert (egg.n_subjects, egg.n_lists, egg.list_length) == (2, 2, 16)
    items = [[c['item'] for c in row] for row in egg.pres.values]
    assert items == PRESENTED
    assert all(type(w) is str for row in items for w in row)
    first = [[c['firstLetter'] for c in row] for row in egg.pres.values]
    assert first == [[w[0] for w in row] for row in PRESENTED]
    assert all(type(x) is str for row in first for x in row)
    recalled = [[c['item'] for c in row if isinstance(c.get('item'), str)]
                for row in egg.rec.values]
    assert recalled == RECALLED
    assert egg.meta == {'ids': ['debugGXQACE:debug6WANP0', 'debugD7W6B2:debugFXJC2D']}
    assert egg.date_created == 'Sun Jun 10 19:34:31 2018'
    assert egg.dist_funcs['category'] == 'match'


def _protocol0_newstr(cls_module, cls_name, base, text):
    """A pickle like the ones Python 2 wrote for future's newstr"""
    return ('ccopy_reg\n_reconstructor\np0\n(c%s\n%s\np1\nc__builtin__\n%s\np2\n'
            'V%s\np3\ntp4\nRp5\n.' % (cls_module, cls_name, base, text)).encode('ascii')


def test_newstr_pickles_become_plain_strings():
    value = legacy._unpickle_data(
        _protocol0_newstr('future.types.newstr', 'newstr', 'unicode', 'APPLE'))
    assert value == 'APPLE' and type(value) is str


def test_newstr_protocol_2_pickle():
    # protocol 2: copy_reg.__newobj__ / NEWOBJ calls newstr.__new__(newstr, text)
    raw = (b'\x80\x02cfuture.types.newstr\nnewstr\nq\x00X\x05\x00\x00\x00APPLEq\x01'
           b'\x85q\x02\x81q\x03.')
    value = legacy._unpickle_data(raw)
    assert value == 'APPLE' and type(value) is str


@pytest.mark.parametrize('module, name, base', [
    ('future.types.newbytes', 'newbytes', 'unicode'),   # not needed: refused
    ('future.types.newstr', 'other', 'unicode'),
    ('os', 'system', 'unicode'),
    ('future.types.newstr', 'newstr', 'list'),            # wrong base class
])
def test_other_reconstructor_pickles_are_refused(module, name, base):
    with pytest.raises(pickle.UnpicklingError):
        legacy._unpickle_data(_protocol0_newstr(module, name, base, 'x'))


def test_reconstructor_with_other_class_is_refused():
    # copy_reg._reconstructor called with a plain data class
    raw = (b'ccopy_reg\n_reconstructor\np0\n(c__builtin__\nset\np1\n'
           b'c__builtin__\nunicode\np2\nVx\np3\ntp4\nRp5\n.')
    with pytest.raises(pickle.UnpicklingError):
        legacy._unpickle_data(raw)
