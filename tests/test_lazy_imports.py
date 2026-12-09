"""
quail's optional packages: imported on first use, never by `import quail`,
and never installed while installation is turned off

Nothing here installs anything. What an install does is checked by hand in
throwaway environments (see the release notes); these tests cover what can be
checked without the network:

- `import quail` imports none of the optional packages
- the module -> extra table of quail/_lazy.py agrees with the extras in the
  metadata of the installed quail
- with installation turned off (in each of the three ways), the first use of
  an optional package that is missing raises an ImportError that names the
  `pip install "quail[<extra>]"` command, and nothing is installed

The tests of the last group only run where the package is missing (the job
that tests quail without its extras); they are skipped where it is installed.
Each runs in a new Python process, because two of the switches are
environment variables that tests/conftest.py overrides for this process.
"""
import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

import quail
from quail import _lazy

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'legacy')
OPTIONAL = ['whisper', 'sqlalchemy', 'h5py', 'hdf5plugin']
SWITCHES = ['SNOOZY_AUTO_INSTALL', 'QUAIL_AUTO_INSTALL', 'set_autoinstall']


def _missing(module):
    return importlib.util.find_spec(module) is None


def _run(code, *args, **env):
    """Runs code in a new Python process with the two switches set from env"""
    environ = {k: v for k, v in os.environ.items()
               if k not in ('SNOOZY_AUTO_INSTALL', 'QUAIL_AUTO_INSTALL')}
    environ.update(MPLBACKEND='Agg', **env)
    return subprocess.run([sys.executable, '-c', code] + list(args),
                          capture_output=True, text=True, env=environ)


# -- import quail ------------------------------------------------------------

def test_import_quail_imports_no_optional_package():
    code = ("import sys, quail, quail.legacy, quail.load, quail._lazy; "
            "print(sorted(m for m in ('whisper', 'torch', 'sqlalchemy', 'h5py', "
            "'hdf5plugin') if m in sys.modules))")
    out = _run(code, SNOOZY_AUTO_INSTALL='0')
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == '[]'
    # an install prints a line to standard error first
    assert 'installing' not in out.stderr


def test_only_lazy_module_names_snoozy():
    root = os.path.dirname(quail.__file__)
    named = []
    for folder, _, files in os.walk(root):
        for name in files:
            if name.endswith('.py'):
                with open(os.path.join(folder, name), encoding='utf-8') as f:
                    if re.search(r'snoozy', f.read()):
                        named.append(os.path.relpath(os.path.join(folder, name), root))
    assert named == ['_lazy.py']


# -- the tables of quail/_lazy.py against the installed metadata --------------

def test_snoozy_is_a_core_requirement():
    core = [Requirement(line) for line in importlib.metadata.requires('quail')
            if 'extra' not in line.partition(';')[2]]
    found = [r for r in core if canonicalize_name(r.name) == 'snoozy']
    assert len(found) == 1
    assert str(found[0].specifier) == '>=0.1.0'
    assert found[0].url is None


def test_every_optional_module_has_an_extra():
    assert sorted(_lazy.EXTRA_FOR_MODULE) == sorted(OPTIONAL)


@pytest.mark.parametrize('module', OPTIONAL)
def test_module_extra_matches_metadata(module):
    extra = _lazy.EXTRA_FOR_MODULE[module]
    declared = importlib.metadata.metadata('quail').get_all('Provides-Extra')
    assert extra in declared
    distribution = _lazy.DISTRIBUTION_FOR_MODULE.get(module, module)
    # what would be installed for this module: the requirements of its extra
    names = [canonicalize_name(Requirement(r).name)
             for r in _lazy.lazy.extra_requirements(extra)]
    assert canonicalize_name(distribution) in names
    assert _lazy.install_command(extra) == 'pip install "quail[%s]"' % extra


# extras that hold development tooling only (running the tests, building the
# documentation): quail never imports their packages at run time, so the lazy
# importer has no entry for them.  They are listed by name on purpose: a new
# extra fails test_every_extra_is_reachable until it is either given entries
# in the lazy importer's table or added here.
DEVELOPMENT_EXTRAS = {'test', 'docs'}


def test_every_extra_is_reachable():
    # each extra of quail that provides optional run-time functionality holds
    # only packages that some entry of the table leads to
    declared = set(importlib.metadata.metadata('quail').get_all('Provides-Extra'))
    assert DEVELOPMENT_EXTRAS <= declared
    assert set(_lazy.EXTRA_FOR_MODULE.values()) == declared - DEVELOPMENT_EXTRAS
    for extra in declared - DEVELOPMENT_EXTRAS:
        wanted = {canonicalize_name(Requirement(r).name)
                  for r in _lazy.lazy.extra_requirements(extra)}
        reached = {canonicalize_name(_lazy.DISTRIBUTION_FOR_MODULE.get(m, m))
                   for m, e in _lazy.EXTRA_FOR_MODULE.items() if e == extra}
        assert wanted == reached


def test_expected_extras():
    assert _lazy.EXTRA_FOR_MODULE == {'whisper': 'speech-decoding',
                                      'sqlalchemy': 'efficient-learning',
                                      'h5py': 'legacy', 'hdf5plugin': 'legacy'}
    assert _lazy.lazy.env_var == 'QUAIL_AUTO_INSTALL'


# -- the switch ---------------------------------------------------------------

def test_installation_is_off_during_tests():
    # tests/conftest.py sets SNOOZY_AUTO_INSTALL=0, which nothing overrides
    assert os.environ['SNOOZY_AUTO_INSTALL'] == '0'
    assert _lazy.autoinstall_enabled() is False
    with quail.set_autoinstall(True):
        assert _lazy.autoinstall_enabled() is False


def test_switches_in_a_new_process():
    code = ("import quail, quail._lazy as L\n"
            "print(L.autoinstall_enabled())\n"
            "with quail.set_autoinstall(False):\n"
            "    print(L.autoinstall_enabled())\n"
            "print(L.autoinstall_enabled())\n")
    assert _run(code).stdout.split() == ['True', 'False', 'True']
    assert _run(code, QUAIL_AUTO_INSTALL='0').stdout.split() == ['False'] * 3
    assert _run(code, QUAIL_AUTO_INSTALL='off').stdout.split() == ['False'] * 3
    assert _run(code, SNOOZY_AUTO_INSTALL='false').stdout.split() == ['False'] * 3
    # set_autoinstall overrides quail's own variable, not the global one
    code = ("import quail, quail._lazy as L\n"
            "with quail.set_autoinstall(True):\n"
            "    print(L.autoinstall_enabled())\n")
    assert _run(code, QUAIL_AUTO_INSTALL='0').stdout.split() == ['True']
    assert _run(code, SNOOZY_AUTO_INSTALL='0').stdout.split() == ['False']


# -- first use of a missing package, with installation turned off -------------

# Each snippet makes the real first use of one optional package and prints
# the error. `before`/`after` list every installed distribution.
_FIRST_USE = '''
import importlib.metadata, importlib.util, os, sqlite3, sys, tempfile
import numpy as np
import quail, quail.legacy
from quail.load import _db2df

module, switch, data = sys.argv[1:4]

def installed():
    return sorted((d.metadata['Name'] or '').lower() + '==' + d.version
                  for d in importlib.metadata.distributions())

def use(folder):
    if module == 'sqlalchemy':
        db = os.path.join(folder, 'participants.db')
        con = sqlite3.connect(db)
        con.execute('CREATE TABLE turkdemo (uniqueid TEXT PRIMARY KEY, '
                    'codeversion TEXT, datastring TEXT)')
        con.commit()
        con.close()
        _db2df(db)
    elif module == 'h5py':
        quail.load_egg(os.path.join(data, 'words.egg'))
    elif module == 'hdf5plugin':
        # compressed with blosc, which h5py cannot decode by itself
        quail.load_egg(os.path.join(data, 'arrays.egg'))
    elif module == 'whisper':
        import scipy.io.wavfile
        wav = os.path.join(folder, 'tone.wav')
        tone = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000))
        scipy.io.wavfile.write(wav, 16000, (tone * 32767).astype(np.int16))
        quail.decode_speech(wav, model_size='tiny')

before = installed()
with tempfile.TemporaryDirectory() as folder:
    try:
        if switch == 'set_autoinstall':
            with quail.set_autoinstall(False):
                use(folder)
        else:
            use(folder)
    except ImportError as error:
        print('ImportError:', error)
    else:
        print('no error')
print('unchanged:', installed() == before)
print('importable:', importlib.util.find_spec(module) is not None)
print('loaded:', module in sys.modules)
'''


@pytest.mark.parametrize('switch', SWITCHES)
@pytest.mark.parametrize('module', OPTIONAL)
def test_first_use_with_installation_off(module, switch):
    if not _missing(module):
        pytest.skip(module + ' is installed')
    if module == 'hdf5plugin':
        # reached only once h5py has opened the file
        h5py = pytest.importorskip('h5py')
        if h5py.h5z.filter_avail(32001):
            pytest.skip('this build of HDF5 decodes blosc by itself')
    # Were the switch under test not to work, an installer would run. These
    # keep it from finding anything, so that even then nothing is installed
    # (and the test fails on the message).
    env = dict(PIP_NO_INDEX='1', UV_NO_INDEX='1', UV_OFFLINE='1', UV_NO_CACHE='1')
    if switch != 'set_autoinstall':
        env[switch] = '0'
    out = _run(_FIRST_USE, module, switch, DATA, **env)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    error = [line for line in lines if line.startswith('ImportError:')]
    assert len(error) == 1, out.stdout + out.stderr

    extra = _lazy.EXTRA_FOR_MODULE[module]
    assert module + ' is not installed' in error[0]
    assert 'pip install "quail[%s]"' % extra in error[0]
    assert 'automatic installation is off' in error[0]
    assert 'failed' not in error[0]
    if switch == 'SNOOZY_AUTO_INSTALL':
        assert 'SNOOZY_AUTO_INSTALL=0' in error[0]
    else:
        assert 'quail.set_autoinstall(True) turns it on' in error[0]
    if module == 'hdf5plugin':
        assert 'blosc' in error[0]
    assert 'unchanged: True' in lines
    assert 'importable: False' in lines
    assert 'loaded: False' in lines
    assert 'installing' not in out.stderr
