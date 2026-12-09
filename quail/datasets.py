"""Download free-recall datasets hosted in the Hugging Face dataset repository
``contextlab/data``.

The repository holds quail eggs in ``behavioral/<name>.egg``, one per study.
Dataset names are citation keys of the Context Lab bibliography (for example
``'Murd62a'``).  In a study with several conditions, ``egg.meta['condition']``
gives the condition of each subject (between-subject conditions) and
``egg.meta['listgroup']`` the condition of each list of each subject
(within-subject conditions).

    >>> import quail
    >>> quail.datasets.list_datasets()                    # doctest: +SKIP
    >>> egg = quail.datasets.load_dataset('PolyEtal09b')   # doctest: +SKIP

Eggs are pickles, so a downloaded file is only loaded if its sha256 matches the
manifest that ships inside quail (``quail/data/datasets_index.json``); the
index files of the repository are never trusted.  Only names in that manifest
can be downloaded, from the fixed revision ``REVISION`` of the repository.

Files are downloaded once to a cache directory (the environment variable
``QUAIL_DATA_DIR``, otherwise the platform cache directory, e.g.
``~/.cache/quail``) and reused afterwards, also without a network connection.
Only the standard library is used for downloading.

The environment variable ``QUAIL_DATA_URL`` replaces the repository URL, e.g.
``file:///path/to/a/local/copy`` (a folder laid out like the repository).  The
files are still checked against the packaged manifest.
"""
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = 'contextlab/data'

#: Placeholder until the upload of contextlab/data.
REVISION_PLACEHOLDER = 'SET-TO-COMMIT-HASH-AFTER-UPLOAD'

#: Commit of ``contextlab/data`` that quail downloads from.  Set with
#: ``python scripts/build_hf_dataset.py --set-revision <commit hash>``.
REVISION = 'da51c58b530a6195958f715da624ed0d9e9dfca0'

#: The manifest shipped with quail: dataset name -> file, sha256, size, DOI,
#: citation, description.
MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                             'datasets_index.json')

_TIMEOUT = 60
_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_FILE = re.compile(r'^(behavioral|eeg)/([A-Za-z0-9._-]+\.egg)$')
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_REVISION = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


def _manifest():
    with open(MANIFEST_PATH) as f:
        return json.load(f)['datasets']


def list_datasets():
    """Returns the names of the hosted datasets (sorted), from the manifest shipped with quail."""
    return sorted(_manifest())


def dataset_info(name):
    """Returns the manifest entry of a dataset: file, sha256, size, DOI, citation, description."""
    datasets = _manifest()
    if not isinstance(name, str) or name not in datasets:
        raise _unknown(name, datasets)
    return dict(datasets[name])


def _unknown(name, datasets):
    by_lower = {n.lower(): n for n in datasets}
    close = difflib.get_close_matches(str(name).lower(), list(by_lower), n=5, cutoff=0.5)
    msg = 'Unknown dataset %r.' % (name,)
    if close:
        msg += ' Did you mean: %s?' % ', '.join(repr(by_lower[c]) for c in close)
    msg += ' quail.datasets.list_datasets() lists all %d datasets.' % len(datasets)
    return ValueError(msg)


def _checked_entry(name):
    """The manifest entry of name, with its file and checksum validated."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError('Invalid dataset name %r.' % (name,))
    entry = dataset_info(name)
    m = _FILE.match(str(entry.get('file', '')))
    if not m:
        raise ValueError('Invalid file %r for dataset %r in the manifest.' % (entry.get('file'), name))
    if not _SHA256.match(str(entry.get('sha256', ''))):
        raise ValueError('Invalid sha256 for dataset %r in the manifest.' % name)
    return m.group(1), m.group(2), entry['sha256']


def data_dir():
    """Returns the cache directory (``QUAIL_DATA_DIR`` or the platform cache directory)."""
    path = os.environ.get('QUAIL_DATA_DIR')
    if not path:
        if sys.platform.startswith('win'):
            root = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
            path = os.path.join(root, 'quail', 'Cache')
        else:
            root = os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
            path = os.path.join(root, 'quail')
    return path


def _source(revision):
    """(base URL, cache subfolder name) for a revision or the QUAIL_DATA_URL override."""
    override = os.environ.get('QUAIL_DATA_URL')
    if override:
        base = override.rstrip('/')
        return base, 'url-' + hashlib.sha256(base.encode()).hexdigest()[:16]
    if revision == REVISION_PLACEHOLDER:
        raise RuntimeError('quail.datasets.REVISION is not set yet (the datasets have not been '
                           'uploaded for this version of quail).')
    if not _REVISION.match(revision):
        raise ValueError('Invalid revision %r.' % (revision,))
    return 'https://huggingface.co/datasets/%s/resolve/%s' % (REPOSITORY, revision), revision


def _inside(root, *parts):
    """Joins parts below root and checks that the real path stays inside root."""
    root = os.path.realpath(root)
    path = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath([root, path]) != root:
        raise ValueError('Path %r is outside the cache directory %r.' % (path, root))
    return path


def _download(url, dest):
    """Downloads url to dest through a temporary file in the same folder."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest), suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(url, timeout=_TIMEOUT) as resp:
            shutil.copyfileobj(resp, out)
        return tmp
    except BaseException:
        os.remove(tmp)
        raise


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(name, revision=None):
    """Downloads a dataset (if not cached), checks its sha256 against the manifest shipped
    with quail and returns the local path."""
    folder, filename, digest = _checked_entry(name)
    base, sub = _source(revision or REVISION)
    path = _inside(data_dir(), sub, folder, filename)
    if os.path.exists(path) and _sha256(path) == digest:
        return path
    url = '%s/%s/%s' % (base, folder, urllib.parse.quote(filename))
    try:
        tmp = _download(url, path)
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError('Could not download %s (%s).' % (url, e)) from e
    got = _sha256(tmp)
    if got != digest:
        os.remove(tmp)
        raise IOError('Checksum mismatch for %s: quail expects sha256 %s, the downloaded file has '
                      '%s. The file was not kept.' % (url, digest, got))
    os.replace(tmp, path)
    return path


def load_dataset(name, revision=None):
    """Loads a hosted dataset as a quail Egg.

    Parameters
    ----------
    name : str
        Dataset name, e.g. ``'PolyEtal09b'`` or ``'Murd62a'``; see
        ``list_datasets()`` and ``dataset_info(name)``.
    revision : str
        Revision of ``contextlab/data`` (default: ``quail.datasets.REVISION``).
        Whatever the revision, the file must match the checksum shipped with quail.

    Returns
    -------
    quail.Egg
    """
    from .load import load_egg
    return load_egg(fetch(name, revision))
