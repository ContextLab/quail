"""
Put the "Open in Colab" badge and the Colab setup cell at the top of every
tutorial notebook in docs/tutorial, and point the downloads of repository
files in the notebooks at REF:

    python scripts/add_colab_cells.py

Running it again replaces the badge, the setup cell and the download URLs, so
it is also how the notebooks are switched to a release.

TODO(release): once quail 0.3.0 is on PyPI, set SOURCE = '>=0.3.0' and
REF = 'master', run this script and re-execute the notebooks
(python docs/execute_notebooks.py).  tests/test_docs.py fails with
QUAIL_RELEASE_CHECK=1 while a notebook installs quail from a git branch.
"""
import os
import re

import nbformat

TUTORIALS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'docs', 'tutorial')
GITHUB = 'ContextLab/quail'

#: Where Colab installs quail from: a pip version specifier ('>=0.3.0') or a
#: git URL ('git+https://github.com/ContextLab/quail@<branch>').
SOURCE = 'git+https://github.com/ContextLab/quail@release-0.3.0'

#: Branch (or tag) of the repository that the badges open and that notebooks
#: download repository files from.
REF = 'release-0.3.0'

#: Extras of quail that a notebook needs in Colab
EXTRAS = {'speech_decoding': 'speech-decoding', 'legacy_eggs': 'legacy'}

BADGE = ('[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]'
         '(https://colab.research.google.com/github/%s/blob/master/docs/tutorial/%s.ipynb)')
RAW = re.compile(r'https://raw\.githubusercontent\.com/ContextLab/quail/[^/\s\'"]+/')
TAG = 'colab-setup'


def requirement(extra=None):
    name = 'quail' + ('[%s]' % extra if extra else '')
    if SOURCE.startswith('git+'):
        return '%s @ %s' % (name, SOURCE)
    return name + SOURCE


def setup_source(name):
    return ('# In Google Colab, install quail first (elsewhere, see the installation instructions)\n'
            'import sys\n'
            "if 'google.colab' in sys.modules:\n"
            '    %%pip install -q "%s"' % requirement(EXTRAS.get(name)))


def update(name):
    path = os.path.join(TUTORIALS, name + '.ipynb')
    nb = nbformat.read(path, as_version=4)
    old = [c for c in nb.cells if TAG in c.metadata.get('tags', [])]
    cells = [c for c in nb.cells if TAG not in c.metadata.get('tags', [])]
    first = cells[0]
    assert first.cell_type == 'markdown', name
    lines = [line for line in first.source.split('\n')
             if not line.startswith('[![Open In Colab]')]
    while lines and not lines[0].strip():
        lines.pop(0)
    first.source = BADGE % (GITHUB, name) + '\n\n' + '\n'.join(lines)
    setup = nbformat.v4.new_code_cell(setup_source(name))
    # hidden in the documentation (nbsphinx); shown in Jupyter and Colab
    setup.metadata = {'tags': [TAG], 'nbsphinx': 'hidden'}
    if nb.nbformat_minor < 5:   # cell ids came with nbformat 4.5
        setup.pop('id', None)
    elif old and 'id' in old[0]:
        setup['id'] = old[0]['id']
    nb.cells = [first, setup] + cells[1:]
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.source = RAW.sub('https://raw.githubusercontent.com/%s/%s/' % (GITHUB, REF),
                                  cell.source)
    nbformat.validate(nb)
    nbformat.write(nb, path)


if __name__ == '__main__':
    for f in sorted(os.listdir(TUTORIALS)):
        if f.endswith('.ipynb'):
            update(f[:-len('.ipynb')])
            print('updated', f)
