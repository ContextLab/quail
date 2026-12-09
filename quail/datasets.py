"""Download free-recall datasets hosted in the Hugging Face dataset repository
``contextlab/data``.

The repository holds quail eggs in ``behavioral/<name>.egg`` and an index
(``index.json``) giving, for every dataset, its file, sha256 checksum, size,
DOI and citation.  Dataset names are citation keys of the Context Lab
bibliography, plus a short label when one paper has several datasets (for
example ``'HowaKaha99-exp1-immediate'``).

    >>> import quail
    >>> quail.datasets.list_datasets()          # doctest: +SKIP
    >>> egg = quail.datasets.load_dataset('PolyEtal09b')   # doctest: +SKIP

Files are downloaded once to a cache directory (the environment variable
``QUAIL_DATA_DIR``, otherwise the platform cache directory, e.g.
``~/.cache/quail``), checked against the sha256 of the index, and reused
afterwards, also without a network connection.  Only the standard library is
used for downloading.

The environment variable ``QUAIL_DATA_URL`` replaces the repository URL, e.g.
``file:///path/to/a/local/copy`` (a folder laid out like the repository).
"""
import difflib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = 'contextlab/data'

#: Revision (commit hash) of ``contextlab/data`` that quail reads by default.
#: To be set to the commit hash of the upload; until then the main branch.
REVISION = 'main'

_TIMEOUT = 60
_index_memo = {}


def _base_url(revision):
    override = os.environ.get('QUAIL_DATA_URL')
    if override:
        return override.rstrip('/')
    return 'https://huggingface.co/datasets/%s/resolve/%s' % (REPOSITORY, revision)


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


def _cache_dir(revision):
    """One folder per source: the revision, or a hash of the QUAIL_DATA_URL override."""
    override = os.environ.get('QUAIL_DATA_URL')
    if override:
        sub = 'url-' + hashlib.sha256(override.rstrip('/').encode()).hexdigest()[:16]
    else:
        sub = revision
    return os.path.join(data_dir(), sub)


def _download(url, dest):
    """Downloads url to dest through a temporary file in the same folder."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest), suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as out, urllib.request.urlopen(url, timeout=_TIMEOUT) as resp:
            shutil.copyfileobj(resp, out)
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _is_commit(revision):
    return len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)


def _index(revision=None, refresh=False):
    """Returns the index (dict) of the repository at `revision`.

    A pinned commit is read from the cache when present.  A branch ('main') is
    downloaded again once per session (or when refresh is True); the cached copy
    is used when the download fails (offline use)."""
    revision = revision or REVISION
    key = (_base_url(revision), revision)
    if key in _index_memo and not refresh:
        return _index_memo[key]
    path = os.path.join(_cache_dir(revision), 'index.json')
    pinned = _is_commit(revision) and not os.environ.get('QUAIL_DATA_URL')
    if refresh or not (pinned and os.path.exists(path)):
        try:
            _download(_base_url(revision) + '/index.json', path)
        except (urllib.error.URLError, OSError) as e:
            if not os.path.exists(path):
                raise ConnectionError('Could not download the dataset index from %s (%s), and no '
                                      'copy is cached in %s.'
                                      % (_base_url(revision), e, os.path.dirname(path))) from e
    with open(path) as f:
        index = json.load(f)
    _index_memo[key] = index
    return index


def list_datasets(revision=None, refresh=False):
    """Returns the names of the hosted datasets (sorted).

    Parameters
    ----------
    revision : str
        Revision of ``contextlab/data`` (default: ``quail.datasets.REVISION``).
    refresh : bool
        Download the index again even if a copy is cached.
    """
    return sorted(_index(revision, refresh)['datasets'])


def dataset_info(name, revision=None):
    """Returns the index entry of a dataset: file, sha256, size, DOI, citation,
    description and source."""
    datasets = _index(revision)['datasets']
    if name not in datasets:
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


def fetch(name, revision=None):
    """Downloads a dataset (if not cached), checks its sha256 and returns the local path."""
    revision = revision or REVISION
    entry = dataset_info(name, revision)
    rel = entry['file']
    path = os.path.join(_cache_dir(revision), *rel.split('/'))
    if os.path.exists(path) and _sha256(path) == entry['sha256']:
        return path
    url = _base_url(revision) + '/' + urllib.parse.quote(rel)
    try:
        _download(url, path)
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError('Could not download %s (%s).' % (url, e)) from e
    digest = _sha256(path)
    if digest != entry['sha256']:
        os.remove(path)
        raise IOError('Checksum mismatch for %s: the index gives sha256 %s, the downloaded file has '
                      '%s. The file was deleted.' % (url, entry['sha256'], digest))
    return path


def load_dataset(name, revision=None):
    """Loads a hosted dataset as a quail Egg.

    Parameters
    ----------
    name : str
        Dataset name, e.g. ``'PolyEtal09b'`` or ``'Murd62a-ll20pr1'``; see
        ``list_datasets()`` and the repository's ``index.md``.
    revision : str
        Revision of ``contextlab/data`` (default: ``quail.datasets.REVISION``).

    Returns
    -------
    quail.Egg
    """
    from .load import load_egg
    return load_egg(fetch(name, revision))
