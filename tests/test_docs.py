"""
Checks of the documentation against the installed package

- every Python code block in README.md runs
- every tutorial notebook in docs/tutorial runs from top to bottom without an
  error and without writing to standard error
- every public name of quail is in the API reference (docs/api.rst)
- the Sphinx build succeeds with warnings treated as errors

Nothing here is mocked: the code blocks and notebooks are executed for real.
Some tests need network access: the README and the Polyn et al. (2009) and
Murdock (1962) tutorials download hosted datasets with quail.datasets (once;
they are cached), and the speech decoding tutorial downloads the Whisper
'tiny' model the first time it runs (it is skipped when openai-whisper is not
installed).

Every notebook starts with an "Open in Colab" badge and a setup cell that
installs quail in Colab (scripts/add_colab_cells.py writes both).  With
QUAIL_RELEASE_CHECK=1, a release version of quail (no 'dev' or 'rc') fails if
a notebook still installs quail, or downloads files, from a git branch.  The tests are skipped when the repository's
docs folder is not there (e.g. when the tests run against an installed wheel).
"""
import inspect
import os
import re
import subprocess
import sys
import types

import pytest

import quail

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(REPO, 'docs')
TUTORIALS = os.path.join(DOCS, 'tutorial')
README = os.path.join(REPO, 'README.md')

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(DOCS, 'conf.py')),
    reason='the docs folder of the repository is not available')

# notebook -> modules it needs beyond quail's core requirements
NOTEBOOK_NEEDS = {
    'speech_decoding': ['whisper'],
    'legacy_eggs': ['h5py', 'hdf5plugin'],
}


def _notebooks():
    if not os.path.isdir(TUTORIALS):
        return []
    return sorted(f[:-len('.ipynb')] for f in os.listdir(TUTORIALS)
                  if f.endswith('.ipynb'))


def _readme_blocks():
    with open(README, encoding='utf-8') as f:
        text = f.read()
    return re.findall(r'^```python\n(.*?)^```', text, flags=re.M | re.S)


def _public_names():
    """Names in the quail namespace that are part of quail's API"""
    names = []
    for name in dir(quail):
        if name.startswith('_'):
            continue
        obj = getattr(quail, name)
        if isinstance(obj, types.ModuleType):
            continue
        module = getattr(obj, '__module__', None) or ''
        if module.split('.')[0] == 'quail' or name in ('set_autoinstall',
                                                       'dist_funcs'):
            names.append(name)
    return names


def test_readme_has_python_blocks():
    assert len(_readme_blocks()) >= 5


def test_readme_code_blocks_run():
    """The Python blocks of the README run in order, in one namespace"""
    code = ('import matplotlib\nmatplotlib.use("Agg")\n'
            'import matplotlib.pyplot as plt\n')
    for block in _readme_blocks():
        code += block + '\nplt.close("all")\n'
    env = dict(os.environ, SNOOZY_AUTO_INSTALL='0')
    result = subprocess.run([sys.executable, '-W', 'error::DeprecationWarning',
                             '-W', 'error::FutureWarning', '-c', code],
                            capture_output=True, text=True, env=env,
                            cwd=REPO, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    assert 'Number of subjects: 1' in result.stdout


def test_readme_images_exist():
    with open(README, encoding='utf-8') as f:
        text = f.read()
    paths = re.findall(r'!\[[^\]]*\]\(([^)\s]+)\)', text)
    local = [p for p in paths if not p.startswith('http')]
    assert local
    for path in local:
        assert os.path.isfile(os.path.join(REPO, path)), path


def test_tutorials_are_listed():
    """Every notebook is in the tutorial index, and the index names no other"""
    with open(os.path.join(DOCS, 'tutorial.rst'), encoding='utf-8') as f:
        listed = re.findall(r'^\s+tutorial/(\S+)\s*$', f.read(), flags=re.M)
    assert sorted(listed) == _notebooks()


@pytest.mark.parametrize('name', _notebooks())
def test_tutorial_notebook_runs(name):
    """The notebook's code cells execute in a fresh kernel, in order"""
    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    pytest.importorskip('ipykernel')
    for module in NOTEBOOK_NEEDS.get(name, []):
        pytest.importorskip(module)

    nb = nbformat.read(os.path.join(TUTORIALS, name + '.ipynb'), as_version=4)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
    os.environ['SNOOZY_AUTO_INSTALL'] = '0'   # inherited by the kernel
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name='python3',
        resources={'metadata': {'path': TUTORIALS}})
    client.execute()   # raises CellExecutionError if a cell fails

    n_code = 0
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        n_code += 1
        for output in cell.outputs:
            assert output.output_type != 'error'
            if output.output_type == 'stream' and output.name == 'stderr':
                raise AssertionError('%s wrote to standard error in the cell '
                                     'starting %r:\n%s'
                                     % (name, cell.source[:60], output.text))
    assert n_code > 0


@pytest.mark.parametrize('name', _notebooks())
def test_tutorial_notebook_is_committed_with_outputs(name):
    """The stored notebooks hold their outputs (the build does not run them)"""
    nbformat = pytest.importorskip('nbformat')
    nb = nbformat.read(os.path.join(TUTORIALS, name + '.ipynb'), as_version=4)
    code = [c for c in nb.cells if c.cell_type == 'code']
    assert any(c.outputs for c in code)
    for cell in code:
        for output in cell.outputs:
            assert output.output_type != 'error'
            assert not (output.output_type == 'stream'
                        and output.name == 'stderr'), cell.source[:60]


def test_public_names_found():
    names = _public_names()
    for expected in ['Egg', 'FriedEgg', 'analyze', 'plot', 'load', 'load_egg',
                     'loadEL', 'load_transcript', 'load_example_data',
                     'df2list', 'stack_eggs', 'crack_egg', 'recmat2egg',
                     'decode_speech', 'Fingerprint', 'OptimalPresenter',
                     'set_autoinstall', 'get_distance', 'dist_funcs']:
        assert expected in names


@pytest.mark.parametrize('name', _public_names())
def test_public_name_in_api_reference(name):
    with open(os.path.join(DOCS, 'api.rst'), encoding='utf-8') as f:
        api = f.read()
    assert re.search(r'^\.\. (auto|py:)\w+:: quail\.%s(\(|\s*$)' % re.escape(name),
                     api, flags=re.M), name


def test_public_methods_have_docstrings():
    """The classes of the API reference are documented with :members:"""
    for cls in (quail.Egg, quail.FriedEgg, quail.Fingerprint,
                quail.OptimalPresenter):
        assert inspect.getdoc(cls)


def test_legacy_readers_in_api_reference():
    with open(os.path.join(DOCS, 'api.rst'), encoding='utf-8') as f:
        api = f.read()
    for name in ['is_legacy_egg', 'load_legacy_egg', 'load_legacy_fegg',
                 'read_legacy_file']:
        assert name in api
    # fried eggs are read with quail.load; load_fegg is internal
    assert 'load_fegg' not in api and not hasattr(quail, 'load_fegg')


def test_sphinx_build(tmp_path):
    """The HTML documentation builds with warnings treated as errors"""
    pytest.importorskip('sphinx')
    pytest.importorskip('furo')
    pytest.importorskip('nbsphinx')
    # QUAIL_DOCS_OFFLINE: do not fetch the intersphinx inventories
    env = dict(os.environ, QUAIL_DOCS_OFFLINE='1', SNOOZY_AUTO_INSTALL='0')
    out = str(tmp_path / 'html')
    result = subprocess.run(
        [sys.executable, '-m', 'sphinx', '-W', '--keep-going', '-b', 'html',
         '-d', str(tmp_path / 'doctrees'), DOCS, out],
        capture_output=True, text=True, env=env, timeout=1200)
    assert result.returncode == 0, (result.stdout[-2000:] + result.stderr[-4000:])

    with open(os.path.join(out, 'api.html'), encoding='utf-8') as f:
        api = f.read()
    for name in _public_names():
        assert 'id="quail.%s"' % name in api or \
            re.search(r'id="quail\.\w+\.%s"' % re.escape(name), api), name
    # a tutorial is rendered with its figures
    with open(os.path.join(out, 'tutorial', 'basic_analyze_and_plot.html'),
              encoding='utf-8') as f:
        assert '<img' in f.read()


COLAB_BADGE = ('[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]'
               '(https://colab.research.google.com/github/ContextLab/quail/blob/master/'
               'docs/tutorial/%s.ipynb)')


def _read_notebook(name):
    import json
    with open(os.path.join(TUTORIALS, name + '.ipynb'), encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb['cells']:
        if isinstance(cell['source'], list):
            cell['source'] = ''.join(cell['source'])
    return nb


@pytest.mark.parametrize('name', _notebooks())
def test_notebook_starts_with_colab_badge_and_setup(name):
    nb = _read_notebook(name)
    first, setup = nb['cells'][:2]
    assert first['cell_type'] == 'markdown'
    lines = first['source'].split('\n')
    assert lines[0] == COLAB_BADGE % name
    # the title follows the badge
    assert [line for line in lines[1:] if line.strip()][0].startswith('# ')
    assert setup['cell_type'] == 'code'
    assert 'colab-setup' in setup['metadata']['tags']
    assert setup['metadata']['nbsphinx'] == 'hidden'
    assert "if 'google.colab' in sys.modules:" in setup['source']
    assert re.search(r'^    %pip install -q "quail(\[[\w-]+\])?( @ git\+https://\S+|>=\S+)"$',
                     setup['source'], flags=re.M), setup['source']
    # exactly one setup cell
    assert sum('colab-setup' in c['metadata'].get('tags', []) for c in nb['cells']) == 1


@pytest.mark.skipif(os.environ.get('QUAIL_RELEASE_CHECK') != '1',
                    reason='set QUAIL_RELEASE_CHECK=1 when preparing a release')
@pytest.mark.parametrize('name', _notebooks())
def test_released_notebooks_do_not_use_a_git_branch(name):
    """At a release, Colab must install quail from PyPI and the notebooks must
    download repository files from master (scripts/add_colab_cells.py: set
    SOURCE and REF)"""
    if re.search(r'dev|rc', quail.__version__):
        pytest.skip('quail %s is not a release' % quail.__version__)
    for cell in _read_notebook(name)['cells']:
        if cell['cell_type'] != 'code':
            continue
        assert 'git+' not in cell['source'], cell['source']
        for ref in re.findall(r'raw\.githubusercontent\.com/ContextLab/quail/([^/]+)/',
                              cell['source']):
            assert ref == 'master', cell['source']
