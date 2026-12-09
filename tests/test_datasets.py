"""Tests of quail.datasets (download of the eggs hosted in the Hugging Face
repository contextlab/data).

The local tests build a real copy of the repository layout with
scripts/build_hf_dataset.py from two real eggs of quail/data and read it
through QUAIL_DATA_URL=file://...  The network tests read the real hosted
repository; they need the upload of contextlab/data and run only when
QUAIL_TEST_HF=1:

    QUAIL_TEST_HF=1 pytest tests/test_datasets.py
"""
import json
import os
import pathlib
import sys

import pytest

import quail
from quail import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import build_hf_dataset  # noqa: E402

# bibliographic data of ZimaEtal18 as in cdl.bib (checked against Crossref)
SOURCES = {'ZimaEtal18': {
    'found': True, 'crossref_ok': True, 'doi': '10.3758/s13428-018-1037-4',
    'apa': 'Ziman, K., Heusser, A. C., Fitzpatrick, P. C., Field, C. E., & Manning, J. R. (2018). '
           'Is automatic speech-to-text transcription ready for use in psychological experiments? '
           '*Behavior Research Methods*, *50*, 2597–2605. '
           'https://doi.org/10.3758/s13428-018-1037-4'}}
SPECS = {
    'automatic': ('ZimaEtal18-automatic', 'ZimaEtal18', 'words', None,
                  'Free recall of word lists; spoken recalls transcribed automatically.'),
    'manual': ('ZimaEtal18-manual', 'ZimaEtal18', 'words', None,
               'Free recall of word lists; spoken recalls transcribed by hand.'),
}


@pytest.fixture(scope='module')
def hf_copy(tmp_path_factory):
    """A local copy of the repository layout with two real eggs."""
    tmp = tmp_path_factory.mktemp('hf')
    sources = tmp / 'sources.json'
    sources.write_text(json.dumps(SOURCES))
    out = tmp / 'hf_data'
    index = build_hf_dataset.build(None, str(sources), str(out), quail_eggs=list(SPECS),
                                   quail_egg_specs=SPECS, commit='0' * 40)
    return out, index


@pytest.fixture
def local(hf_copy, tmp_path, monkeypatch):
    """quail.datasets pointed at the local copy, with an empty cache."""
    out, index = hf_copy
    monkeypatch.setenv('QUAIL_DATA_URL', out.as_uri())
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path / 'cache'))
    datasets._index_memo.clear()
    yield out, index, tmp_path / 'cache'
    datasets._index_memo.clear()


def test_build_layout(hf_copy):
    out, index = hf_copy
    assert sorted(p.name for p in out.iterdir()) == ['README.md', 'behavioral', 'index.json', 'index.md']
    assert sorted(p.name for p in (out / 'behavioral').iterdir()) == [
        'ZimaEtal18-automatic.egg', 'ZimaEtal18-manual.egg']
    on_disk = json.loads((out / 'index.json').read_text())
    assert on_disk == json.loads(json.dumps(index))
    entry = on_disk['datasets']['ZimaEtal18-automatic']
    assert entry['file'] == 'behavioral/ZimaEtal18-automatic.egg'
    assert entry['sha256'] == build_hf_dataset.sha256(str(out / entry['file']))
    assert entry['size'] == os.path.getsize(out / entry['file'])
    assert entry['doi'] == '10.3758/s13428-018-1037-4'
    assert entry['n_subjects'] == 30 and entry['list_length'] == 16
    card = (out / 'README.md').read_text()
    assert card.startswith('---\npretty_name:') and 'license' not in card.split('---')[1]
    assert '## ZimaEtal18-manual' in (out / 'index.md').read_text()


def test_list_and_load(local):
    out, index, cache = local
    assert datasets.list_datasets() == ['ZimaEtal18-automatic', 'ZimaEtal18-manual']
    egg = datasets.load_dataset('ZimaEtal18-automatic')
    assert isinstance(egg, quail.Egg)
    ref = quail.load_egg(os.path.join(ROOT, 'quail', 'data', 'automatic.egg'))
    assert egg.n_subjects == ref.n_subjects == 30
    # cells are dicts and {'item': nan} != {'item': nan}, so compare their text
    assert egg.pres.astype(str).equals(ref.pres.astype(str))
    assert egg.rec.astype(str).equals(ref.rec.astype(str))
    assert datasets.dataset_info('ZimaEtal18-manual')['citation'].startswith('Ziman, K.')
    cached = list(cache.rglob('*.egg'))
    assert [p.name for p in cached] == ['ZimaEtal18-automatic.egg']


def test_cache_reused_offline(local, monkeypatch):
    out, index, cache = local
    path = datasets.fetch('ZimaEtal18-manual')
    mtime = os.stat(path).st_mtime_ns
    # the source disappears: the cached index and egg are used
    monkeypatch.setenv('QUAIL_DATA_URL', (out.parent / 'gone').as_uri())
    monkeypatch.setattr(datasets, '_cache_dir', lambda revision, _c=str(pathlib.Path(path).parent.parent): _c)
    datasets._index_memo.clear()
    egg = datasets.load_dataset('ZimaEtal18-manual')
    assert egg.n_subjects == 30
    assert os.stat(path).st_mtime_ns == mtime


def test_checksum_mismatch_raises(local, tmp_path, monkeypatch):
    out, index, cache = local
    bad = tmp_path / 'bad'
    (bad / 'behavioral').mkdir(parents=True)
    for p in (out / 'behavioral').iterdir():
        (bad / 'behavioral' / p.name).write_bytes(p.read_bytes())
    (bad / 'index.json').write_text((out / 'index.json').read_text())
    # a different real egg under the name of the first: its sha256 does not match the index
    (bad / 'behavioral' / 'ZimaEtal18-automatic.egg').write_bytes(
        (out / 'behavioral' / 'ZimaEtal18-manual.egg').read_bytes())
    monkeypatch.setenv('QUAIL_DATA_URL', bad.as_uri())
    datasets._index_memo.clear()
    with pytest.raises(IOError, match='Checksum mismatch'):
        datasets.load_dataset('ZimaEtal18-automatic')
    assert not list(cache.rglob('ZimaEtal18-automatic.egg'))
    # a cached file that was altered is downloaded again (and fails again here)
    good = datasets.fetch('ZimaEtal18-manual')
    with open(good, 'ab') as f:
        f.write(b'x')
    monkeypatch.setenv('QUAIL_DATA_URL', out.as_uri())
    datasets._index_memo.clear()
    monkeypatch.setattr(datasets, '_cache_dir', lambda revision, _c=str(pathlib.Path(good).parent.parent): _c)
    path = datasets.fetch('ZimaEtal18-manual')
    assert build_hf_dataset.sha256(path) == index['datasets']['ZimaEtal18-manual']['sha256']


def test_unknown_name(local):
    with pytest.raises(ValueError, match="Did you mean: 'ZimaEtal18-manual'"):
        datasets.load_dataset('zimaetal18-manul')
    with pytest.raises(ValueError, match='Unknown dataset'):
        datasets.load_dataset('nothing-like-it')


def test_no_index_no_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('QUAIL_DATA_URL', (tmp_path / 'missing').as_uri())
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path / 'cache'))
    datasets._index_memo.clear()
    with pytest.raises(ConnectionError, match='no copy is cached'):
        datasets.list_datasets()
    datasets._index_memo.clear()


def test_default_cache_dir(monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_DIR', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', '/some/cache')
    if not sys.platform.startswith('win'):
        assert datasets.data_dir() == os.path.join('/some/cache', 'quail')


# real hosted repository (needs the upload of contextlab/data) -------------------------

hf = pytest.mark.skipif(os.environ.get('QUAIL_TEST_HF') != '1',
                        reason='set QUAIL_TEST_HF=1 to test against huggingface.co/datasets/'
                               'contextlab/data (needs the upload)')


@hf
def test_hf_index(tmp_path, monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_URL', raising=False)
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path))
    datasets._index_memo.clear()
    names = datasets.list_datasets()
    assert 'PolyEtal09b' in names and 'Murd62a-ll20pr1' in names
    assert not list((tmp_path).rglob('*.egg'))


@hf
def test_hf_load(tmp_path, monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_URL', raising=False)
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path))
    datasets._index_memo.clear()
    egg = datasets.load_dataset('Murd62a-ll10pr2')
    assert egg.n_subjects == 15 and egg.list_length == 10
    egg = datasets.load_dataset('PolyEtal09b')
    assert egg.n_subjects == 45 and egg.list_length == 24
    assert egg.meta['name'] == 'PolyEtal09b'
