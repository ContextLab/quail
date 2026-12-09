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

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store',
                    '**.ipynb_checkpoints']

html_theme = 'furo'
html_title = 'quail %s' % release
html_static_path = ['_static']
html_css_files = ['custom.css']



# The table of hosted datasets on the Datasets page (directive ``hosted-datasets``),
# made at build time from the manifest shipped with quail.
MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'quail', 'data',
                        'datasets_index.json')


def hosted_datasets_rst(manifest=MANIFEST):
    """reStructuredText list-table of the datasets of the manifest"""
    import json
    import re
    with open(manifest, encoding='utf-8') as f:
        datasets = json.load(f)['datasets']

    def cell(text):
        # citations use markdown emphasis (*Journal*, *12*(3)); \ (escaped space) lets the
        # emphasis touch the text around it in reStructuredText
        def emphasis(m):
            before = '' if m.start() == 0 or text[m.start() - 1].isspace() else '\\ '
            after = text[m.end():m.end() + 1]
            return '%s*%s*%s' % (before, m.group(1),
                                 '\\ ' if after and (after.isalnum() or after == '(') else '')
        text = re.sub(r'\*([^*]+)\*', emphasis, text)
        return text.replace('\n', ' ').strip()

    lines = ['.. list-table::', '   :header-rows: 1', '   :widths: 14 36 50',
             '   :class: datasets-table', '',
             '   * - Name', '     - Paper', '     - Description']
    for name, entry in sorted(datasets.items()):
        doi = entry['doi']
        citation = cell(entry['citation']).replace('https://doi.org/%s' % doi, '').strip()
        lines += ['   * - ``%s``' % name,
                  '     - %s `doi:%s <https://doi.org/%s>`__' % (citation, doi, doi),
                  '     - %s' % cell(entry['description'])]
    return '\n'.join(lines) + '\n'


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import Directive
    from docutils.statemachine import StringList

    class HostedDatasets(Directive):
        has_content = False

        def run(self):
            node = nodes.container()
            self.state.nested_parse(StringList(hosted_datasets_rst().splitlines(),
                                               source=MANIFEST), self.content_offset, node)
            self.state.document.settings.record_dependencies.add(os.path.abspath(MANIFEST))
            return node.children

    app.add_directive('hosted-datasets', HostedDatasets)
