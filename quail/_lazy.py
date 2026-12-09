"""
Optional dependencies of quail, imported (and installed) on first use

quail's optional packages are not imported by `import quail`. The function
that needs one asks for it here, at the point where it is first used::

    from ._lazy import lazy_import

    def read(path):
        h5py = lazy_import('h5py', purpose='reading eggs saved by quail 0.2.x')

If the package is missing, the requirements of the quail extra that provides
it (as declared in quail's pyproject.toml, read from the installed package
metadata) are installed into the running Python environment, and the package
is then imported. This is done by the `snoozy` package; this module is
the only place in quail that names it.

Installing can be turned off, in which case a missing package raises an
ImportError that names the `pip install "quail[<extra>]"` command to run:

- `quail.set_autoinstall(False)` (or `with quail.set_autoinstall(False): ...`)
- the environment variable `QUAIL_AUTO_INSTALL=0` (quail only)
- the environment variable `SNOOZY_AUTO_INSTALL=0` (every package that
  uses snoozy; `set_autoinstall(True)` cannot override it)
"""
from snoozy import LazyImporter

# top-level import name -> the quail extra (in pyproject.toml) that provides it
EXTRA_FOR_MODULE = {
    'whisper': 'speech-decoding',
    'sqlalchemy': 'efficient-learning',
    'h5py': 'legacy',
    'hdf5plugin': 'legacy',
}

# top-level import name -> distribution name, where the two differ
DISTRIBUTION_FOR_MODULE = {
    'whisper': 'openai-whisper',
}

lazy = LazyImporter(
    'quail',
    extra_for_module=EXTRA_FOR_MODULE,
    distribution_for_module=DISTRIBUTION_FOR_MODULE,
    set_autoinstall_name='quail.set_autoinstall',
)

lazy_import = lazy.lazy_import
set_autoinstall = lazy.set_autoinstall
autoinstall_enabled = lazy.autoinstall_enabled
install_command = lazy.install_command
