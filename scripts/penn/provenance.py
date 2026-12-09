"""What a build of the hosted datasets depends on, so that it can be done again.

Used by ``scripts/penn/convert_all.py`` and ``scripts/build_hf_dataset.py``:

- ``git_state()``: the quail commit (full hash), its commit date, and the files under
  ``REPRO_PATHS`` that differ from it (uncommitted or untracked changes).
- ``require_clean(allow_dirty)``: stops with an error when there are such changes, unless
  ``allow_dirty`` (a build made that way is marked ``reproducible: false``).
- ``environment()``: Python version and the versions of the packages that write the eggs.
"""
import os
import platform
import subprocess
import sys

QUAIL_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# everything in the quail tree that can change the eggs, the index files or the card
REPRO_PATHS = ('quail', 'scripts/penn', 'scripts/build_hf_dataset.py', 'pyproject.toml',
               'requirements.txt', 'setup.py', 'setup.cfg', 'MANIFEST.in')

# outputs of the build that live in the tree (not inputs)
OUTPUT_PATHS = ('quail/data/datasets_index.json',)

PACKAGES = ('numpy', 'pandas', 'scipy', 'joblib', 'quail')


class DirtyTreeError(RuntimeError):
    pass


def _git(*args, strip=True):
    out = subprocess.run(['git', '-C', QUAIL_ROOT] + list(args), capture_output=True,
                         text=True, check=True).stdout
    return out.strip() if strip else out


def git_state():
    """dict(commit, commit_date, dirty): commit is the full hash of HEAD, commit_date its
    committer date (ISO 8601), dirty the sorted list of changed or untracked paths under
    REPRO_PATHS (``__pycache__`` and ``.pyc`` files, and the outputs OUTPUT_PATHS, are
    ignored)."""
    commit = _git('rev-parse', 'HEAD')
    commit_date = _git('show', '-s', '--format=%cI', commit)
    status = _git('status', '--porcelain', '--untracked-files=all', '--', *REPRO_PATHS,
                  *(':(exclude)%s' % p for p in OUTPUT_PATHS), strip=False)
    dirty = sorted({line[3:] for line in status.splitlines()
                    if line.strip() and '__pycache__' not in line and not line.endswith('.pyc')})
    return dict(commit=commit, commit_date=commit_date, dirty=dirty)


def commit_date(commit):
    """Committer date (ISO 8601) of `commit`, or None if git does not know it."""
    try:
        return _git('show', '-s', '--format=%cI', commit)
    except (OSError, subprocess.CalledProcessError):
        return None


def require_clean(allow_dirty, what):
    """git_state(), or an error if the tree has changes that affect the output and not
    allow_dirty."""
    state = git_state()
    if state['dirty'] and not allow_dirty:
        raise DirtyTreeError(
            '%s: the quail tree has uncommitted changes that affect the output, so the result '
            'could not be reproduced from commit %s:\n  %s\nCommit them (or stash them) and run '
            'again. --allow-dirty runs anyway; the result is then marked "reproducible": false '
            'and must not be uploaded.' % (what, state['commit'], '\n  '.join(state['dirty'])))
    return state


def quail_outside_tree():
    """None if the quail that is imported is the one of this tree (the code of the
    recorded commit), else a description of where it comes from."""
    import quail
    here = os.path.realpath(os.path.join(QUAIL_ROOT, 'quail'))
    there = os.path.realpath(os.path.dirname(quail.__file__))
    if there != here:
        return 'quail is imported from %s, not from this tree (%s)' % (there, here)
    return None


def environment(require_tree=True):
    """Python version and versions of the packages that write the eggs.  With
    require_tree (the default), the quail that is imported must be the one of this tree;
    otherwise the caller checks quail_outside_tree() itself."""
    from importlib.metadata import version
    outside = quail_outside_tree()
    if outside and require_tree:
        raise RuntimeError(outside)
    env = dict(python=platform.python_version(), implementation=platform.python_implementation())
    env['packages'] = {p: version(p) for p in PACKAGES}
    return env


def main_guard(fn):
    """Runs fn(), turning a DirtyTreeError into a message and exit status 2."""
    try:
        return fn()
    except DirtyTreeError as e:
        print('ERROR: %s' % e, file=sys.stderr)
        return 2
