"""Tests of quail.datasets (download of the eggs hosted in the Hugging Face
repository contextlab/data) and of scripts/build_hf_dataset.py.

The local tests build a real copy of the repository layout, and its manifest,
with scripts/build_hf_dataset.py from two real eggs of quail/data, and read it
through QUAIL_DATA_URL=file://...  The network tests read the real hosted
repository with the manifest shipped with quail; they need the upload of
contextlab/data (and quail.datasets.REVISION set to its commit) and run only
when QUAIL_TEST_HF=1:

    QUAIL_TEST_HF=1 pytest tests/test_datasets.py
"""
import json
import os
import sys
import urllib.request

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
    """A local copy of the repository layout with two real eggs, and its manifest."""
    tmp = tmp_path_factory.mktemp('hf')
    sources = tmp / 'sources.json'
    sources.write_text(json.dumps(SOURCES))
    out = tmp / 'hf_data'
    manifest = tmp / 'datasets_index.json'
    index = build_hf_dataset.build(None, str(sources), str(out), quail_eggs=list(SPECS),
                                   quail_egg_specs=SPECS, commit='0' * 40, manifest=str(manifest))
    return out, index, manifest


@pytest.fixture
def local(hf_copy, tmp_path, monkeypatch):
    """quail.datasets pointed at the local copy and its manifest, with an empty cache."""
    out, index, manifest = hf_copy
    monkeypatch.setenv('QUAIL_DATA_URL', out.as_uri())
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path / 'cache'))
    monkeypatch.setattr(datasets, 'MANIFEST_PATH', str(manifest))
    return out, index, manifest, tmp_path / 'cache'


def copy_tree(src, dest):
    (dest / 'behavioral').mkdir(parents=True)
    for p in (src / 'behavioral').iterdir():
        (dest / 'behavioral' / p.name).write_bytes(p.read_bytes())
    (dest / 'index.json').write_text((src / 'index.json').read_text())


def test_build_layout(hf_copy):
    out, index, manifest = hf_copy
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
    packaged = json.loads(manifest.read_text())['datasets']['ZimaEtal18-automatic']
    assert packaged == {k: entry[k] for k in build_hf_dataset.MANIFEST_KEYS}
    card = (out / 'README.md').read_text()
    assert card.startswith('---\npretty_name:') and 'license' not in card.split('---')[1]
    assert 'NEEDS MAINTAINER WORDING' not in card
    assert 'The source archive does not state a license.' in card
    assert '## ZimaEtal18-manual' in (out / 'index.md').read_text()


def test_packaged_manifest_is_valid():
    """The manifest shipped with quail: every entry has a valid file name and sha256."""
    names = datasets.list_datasets()
    assert names == sorted(names)
    for name in names:
        folder, filename, digest = datasets._checked_entry(name)
        assert filename == name + '.egg' and folder == 'behavioral'


def test_list_and_load(local):
    out, index, manifest, cache = local
    assert datasets.list_datasets() == ['ZimaEtal18-automatic', 'ZimaEtal18-manual']
    egg = datasets.load_dataset('ZimaEtal18-automatic')
    assert isinstance(egg, quail.Egg)
    ref = quail.load_egg(os.path.join(os.path.dirname(quail.__file__), 'data', 'automatic.egg'))
    assert egg.n_subjects == ref.n_subjects == 30
    # cells are dicts and {'item': nan} != {'item': nan}, so compare their text
    assert egg.pres.astype(str).equals(ref.pres.astype(str))
    assert egg.rec.astype(str).equals(ref.rec.astype(str))
    assert datasets.dataset_info('ZimaEtal18-manual')['citation'].startswith('Ziman, K.')
    assert [p.name for p in cache.rglob('*.egg')] == ['ZimaEtal18-automatic.egg']


def test_cache_reused_offline(local, tmp_path, monkeypatch):
    out, index, manifest, cache = local
    src = tmp_path / 'src'
    copy_tree(out, src)
    monkeypatch.setenv('QUAIL_DATA_URL', src.as_uri())
    path = datasets.fetch('ZimaEtal18-manual')
    mtime = os.stat(path).st_mtime_ns
    # the source disappears: the cached egg is used
    for p in (src / 'behavioral').iterdir():
        p.unlink()
    egg = datasets.load_dataset('ZimaEtal18-manual')
    assert egg.n_subjects == 30
    assert os.stat(path).st_mtime_ns == mtime


def test_tampered_file_with_matching_remote_index_is_refused(local, tmp_path, monkeypatch):
    out, index, manifest, cache = local
    bad = tmp_path / 'bad'
    copy_tree(out, bad)
    # another real egg under the name of the first, and a remote index that vouches for it
    target = bad / 'behavioral' / 'ZimaEtal18-automatic.egg'
    target.write_bytes((out / 'behavioral' / 'ZimaEtal18-manual.egg').read_bytes())
    remote = json.loads((bad / 'index.json').read_text())
    remote['datasets']['ZimaEtal18-automatic']['sha256'] = build_hf_dataset.sha256(str(target))
    (bad / 'index.json').write_text(json.dumps(remote))
    monkeypatch.setenv('QUAIL_DATA_URL', bad.as_uri())
    with pytest.raises(IOError, match='Checksum mismatch'):
        datasets.load_dataset('ZimaEtal18-automatic')
    assert not list(cache.rglob('*.egg')) and not list(cache.rglob('*.part'))


def test_altered_cached_file_is_downloaded_again(local):
    out, index, manifest, cache = local
    path = datasets.fetch('ZimaEtal18-manual')
    with open(path, 'ab') as f:
        f.write(b'x')
    path = datasets.fetch('ZimaEtal18-manual')
    assert build_hf_dataset.sha256(path) == index['datasets']['ZimaEtal18-manual']['sha256']


@pytest.mark.parametrize('file', ['behavioral/../../evil.egg', '../behavioral/x.egg',
                                  '/etc/x.egg', 'behavioral/x.pkl', 'other/x.egg',
                                  'behavioral/sub/x.egg'])
def test_manifest_entry_outside_the_layout_is_refused(local, tmp_path, monkeypatch, file):
    out, index, manifest, cache = local
    m = json.loads(manifest.read_text())
    m['datasets']['ZimaEtal18-manual']['file'] = file
    bad = tmp_path / 'manifest.json'
    bad.write_text(json.dumps(m))
    monkeypatch.setattr(datasets, 'MANIFEST_PATH', str(bad))
    with pytest.raises(ValueError, match='Invalid file'):
        datasets.load_dataset('ZimaEtal18-manual')
    assert not (tmp_path / 'evil.egg').exists()


def test_cache_path_stays_inside_the_cache(tmp_path):
    root = tmp_path / 'cache'
    root.mkdir()
    assert datasets._inside(str(root), 'rev', 'behavioral', 'a.egg').startswith(os.path.realpath(root))
    with pytest.raises(ValueError, match='outside the cache'):
        datasets._inside(str(root), '..', 'behavioral', 'a.egg')


def test_unknown_or_invalid_name_makes_no_request(local, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError('network request made')
    monkeypatch.setattr(urllib.request, 'urlopen', no_network)
    with pytest.raises(ValueError, match="Did you mean: 'ZimaEtal18-manual'"):
        datasets.load_dataset('zimaetal18-manul')
    with pytest.raises(ValueError, match='Unknown dataset'):
        datasets.load_dataset('nothing-like-it')
    with pytest.raises(ValueError):
        datasets.load_dataset('../ZimaEtal18-manual')


def test_revision_placeholder(monkeypatch, tmp_path):
    monkeypatch.delenv('QUAIL_DATA_URL', raising=False)
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path))
    if datasets.REVISION == datasets.REVISION_PLACEHOLDER and datasets.list_datasets():
        with pytest.raises(RuntimeError, match='REVISION is not set'):
            datasets.fetch(datasets.list_datasets()[0])
    with pytest.raises(ValueError, match='Invalid revision'):
        datasets._source('../main')


def test_set_revision(tmp_path):
    src = open(datasets.__file__).read()
    copy = tmp_path / 'datasets.py'
    copy.write_text(src)
    build_hf_dataset.set_revision('a' * 40, str(copy))
    assert "\nREVISION = '%s'\n" % ('a' * 40) in copy.read_text()
    with pytest.raises(ValueError):
        build_hf_dataset.set_revision('main', str(copy))


def test_default_cache_dir(monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_DIR', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', '/some/cache')
    if not sys.platform.startswith('win'):
        assert datasets.data_dir() == os.path.join('/some/cache', 'quail')


def test_old_example_names_point_to_the_hosted_data():
    with pytest.raises(ValueError, match=r"load_dataset\('PolyEtal09b'\)"):
        quail.load_example_data('cmr')
    with pytest.raises(ValueError, match=r"load_dataset\('Murd62a'\)"):
        quail.load_example_data('murd62')


# real hosted repository (needs the upload of contextlab/data) -------------------------

hf = pytest.mark.skipif(os.environ.get('QUAIL_TEST_HF') != '1',
                        reason='set QUAIL_TEST_HF=1 to test against huggingface.co/datasets/'
                               'contextlab/data (needs the upload and quail.datasets.REVISION)')


@hf
def test_hf_load(tmp_path, monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_URL', raising=False)
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path))
    egg = datasets.load_dataset('Murd62a')
    assert egg.n_subjects == 90 and egg.list_length == 40
    assert egg.meta['list_length'] == [10, 15, 20, 30, 40]
    assert [egg.meta['condition'].count(c) for c in dict.fromkeys(egg.meta['condition'])] == [15] * 6
    egg = datasets.load_dataset('PolyEtal09b')
    assert egg.n_subjects == 45 and egg.list_length == 24
    assert egg.meta['name'] == 'PolyEtal09b'


@hf
def test_hf_every_dataset_matches_the_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv('QUAIL_DATA_URL', raising=False)
    monkeypatch.setenv('QUAIL_DATA_DIR', str(tmp_path))
    for name in datasets.list_datasets():
        assert os.path.getsize(datasets.fetch(name)) == datasets.dataset_info(name)['size']


def test_build_is_deterministic_and_records_how(hf_copy, tmp_path):
    """A second build gives the same files byte for byte; the index records the commit,
    the environment and the commands, and no build time."""
    out, index, manifest = hf_copy
    out2 = tmp_path / 'again'
    manifest2 = tmp_path / 'datasets_index.json'
    build_hf_dataset.build(None, str(out.parent / 'sources.json'), str(out2),
                           quail_eggs=list(SPECS), quail_egg_specs=SPECS, commit='0' * 40,
                           manifest=str(manifest2))
    files = sorted(p.relative_to(out) for p in out.rglob('*') if p.is_file())
    assert files == sorted(p.relative_to(out2) for p in out2.rglob('*') if p.is_file())
    for rel in files:
        assert (out / rel).read_bytes() == (out2 / rel).read_bytes(), rel
    assert manifest.read_bytes() == manifest2.read_bytes()
    # the commit was given by the caller (and the sources file is not in the tree):
    # recorded as not reproducible, and the card says so
    assert index['quail_commit'] == '0' * 40 and index['reproducible'] is False
    assert index['built'] is None  # git does not know the commit: no date
    rep = index['reproduce']
    assert rep['build_environment']['packages']['quail'] == quail.__version__
    assert any('convert_all.py' in c for c in rep['commands'])
    assert rep['sources']['sha256'] == build_hf_dataset.sha256(str(out.parent / 'sources.json'))
    card = (out / 'README.md').read_text()
    assert 'This build is not reproducible and must not be uploaded' in card
    assert 'with uncommitted changes' not in card + (out / 'index.md').read_text()
    # --verify: every file matches the manifest, but the build is not reproducible
    assert build_hf_dataset.verify(str(out), str(manifest)) == [
        'index.json: "reproducible" is not true']
    (out2 / 'behavioral' / 'ZimaEtal18-manual.egg').write_bytes(b'changed')
    assert any('ZimaEtal18-manual.egg: sha256' in line
               for line in build_hf_dataset.verify(str(out2), str(manifest)))
