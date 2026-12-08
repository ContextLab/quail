"""Sphinx configuration for the quail documentation."""
import os
from importlib.metadata import version as _version

project = 'quail'
author = 'Contextual Dynamics Laboratory'
copyright = '2017, Contextual Dynamics Laboratory'

# the version of the installed package (pyproject.toml is the single source)
release = _version('quail')
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'nbsphinx',
]

# Tutorials are notebooks that are executed locally and committed with their
# outputs; they are not run when the documentation is built.
nbsphinx_execute = 'never'

# quail's docstrings are in numpy style
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_custom_sections = ['Lists of results']

autodoc_member_order = 'bysource'
autodoc_typehints = 'none'

# Set QUAIL_DOCS_OFFLINE=1 to build without fetching the inventories below
# (cross-references to other projects are then left as plain text).
if os.environ.get('QUAIL_DOCS_OFFLINE') == '1':
    intersphinx_mapping = {}
else:
    intersphinx_mapping = {
        'python': ('https://docs.python.org/3', None),
        'numpy': ('https://numpy.org/doc/stable/', None),
        'pandas': ('https://pandas.pydata.org/docs/', None),
        'scipy': ('https://docs.scipy.org/doc/scipy/', None),
        'matplotlib': ('https://matplotlib.org/stable/', None),
        'seaborn': ('https://seaborn.pydata.org/', None),
    }

exclude_patterns = ['_build', 'issues', 'Thumbs.db', '.DS_Store',
                    '**.ipynb_checkpoints']

html_theme = 'furo'
html_title = 'quail %s' % release
html_static_path = ['_static']
html_css_files = ['custom.css']


def _blank_line_before_lists(app, what, name, obj, options, lines):
    """
    reStructuredText needs a blank line between a paragraph and a bullet list
    that follows it; some docstrings have none ("Can be provided as:" directly
    followed by "- Nested list ...").  Add it, so that the list is rendered as
    a list.
    """
    out = []
    for line in lines:
        text = line.strip()
        if text.startswith('- ') and out and out[-1].strip() \
                and not out[-1].strip().startswith('- ') \
                and len(line) - len(line.lstrip()) >= len(out[-1]) - len(out[-1].lstrip()) \
                and out[-1].rstrip().endswith(':'):
            out.append('')
        out.append(line)
    lines[:] = out


def setup(app):
    # connected before napoleon converts the numpy-style sections
    app.connect('autodoc-process-docstring', _blank_line_before_lists, priority=400)

