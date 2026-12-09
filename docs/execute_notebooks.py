"""
Execute the tutorial notebooks in place, so that their stored outputs come
from the installed version of quail

    python docs/execute_notebooks.py            # all notebooks
    python docs/execute_notebooks.py egg naturalistic

Each notebook in docs/tutorial is run from top to bottom in a fresh kernel and
saved with its outputs.  The script stops with an error if a cell fails or
writes to standard error.  The speech decoding and legacy tutorials need the
speech-decoding and legacy extras of quail (and ffmpeg).
"""
import os
import sys

import nbformat
from nbclient import NotebookClient

TUTORIALS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tutorial')


def execute(name):
    path = os.path.join(TUTORIALS, name + '.ipynb')
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name='python3',
                   resources={'metadata': {'path': TUTORIALS}}).execute()
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        cell.metadata.pop('execution', None)
        for output in cell.outputs:
            if output.output_type == 'stream' and output.name == 'stderr':
                raise RuntimeError('%s: a cell wrote to standard error:\n%s\n%s'
                                   % (name, cell.source, output.text))
    nbformat.write(nb, path)


if __name__ == '__main__':
    # the notebooks must never install optional packages by themselves
    os.environ['SNOOZY_AUTO_INSTALL'] = '0'
    names = sys.argv[1:] or sorted(f[:-len('.ipynb')] for f in os.listdir(TUTORIALS)
                                   if f.endswith('.ipynb'))
    for name in names:
        execute(name)
        print('executed', name)
