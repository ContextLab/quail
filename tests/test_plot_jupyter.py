"""
Plots in a Jupyter kernel without `%matplotlib inline`

In a fresh kernel the matplotlib backend is chosen when the first figure is
made.  quail.plot used to draw inside matplotlib.rc_context(), which puts
every rc setting back on exit, including 'interactive', which the inline
backend had just turned on: only the first plot of a session was displayed.

The notebooks here are run for real, in a kernel of the Python that runs the
tests.
"""
import json
import os
import sys

import pytest

nbformat = pytest.importorskip('nbformat')
nbclient = pytest.importorskip('nbclient')
pytest.importorskip('ipykernel')
pytest.importorskip('matplotlib_inline')

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def run_cells(tmp_path, monkeypatch):
    """Runs code cells in a fresh kernel and returns the executed cells"""
    spec = tmp_path / 'jupyter' / 'kernels' / 'quail-test'
    spec.mkdir(parents=True)
    (spec / 'kernel.json').write_text(json.dumps({
        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f',
                 '{connection_file}'],
        'display_name': 'quail-test', 'language': 'python'}))
    monkeypatch.setenv('JUPYTER_PATH', str(tmp_path / 'jupyter'))
    # the kernel chooses its own backend, as in a notebook
    monkeypatch.delenv('MPLBACKEND', raising=False)
    monkeypatch.setenv('PYTHONPATH', REPO + os.pathsep +
                       os.environ.get('PYTHONPATH', ''))

    def run(*sources):
        nb = nbformat.v4.new_notebook()
        nb.cells = [nbformat.v4.new_code_cell(source) for source in sources]
        nbclient.NotebookClient(
            nb, timeout=600, kernel_name='quail-test',
            resources={'metadata': {'path': str(tmp_path)}}).execute()
        return nb.cells
    return run


def images(cell):
    return [output for output in cell.outputs
            if output.output_type in ('display_data', 'execute_result')
            and 'image/png' in output.get('data', {})]


def text(cell):
    return ''.join(output.text for output in cell.outputs
                   if output.output_type == 'stream')


def test_every_plot_of_a_session_is_displayed(run_cells):
    first, second, third = run_cells(
        "import quail\n"
        "egg = quail.load_example_data('automatic')\n"
        "spc = egg.analyze('spc')\n"
        "ax = spc.plot()",
        "ax = spc.plot()",
        "ax = egg.analyze('fingerprint').plot()")
    assert len(images(first)) == 1
    assert len(images(second)) == 1
    assert len(images(third)) == 1


def test_plot_in_a_kernel_keeps_interactive_mode_and_color_cycle(run_cells):
    first, second = run_cells(
        "import matplotlib as mpl\n"
        "import quail\n"
        "cycle = mpl.rcParams['axes.prop_cycle']\n"
        "egg = quail.load_example_data('automatic')\n"
        "ax = egg.analyze('spc').plot()\n"
        "print(mpl.is_interactive(), mpl.rcParams['axes.prop_cycle'] == cycle)",
        "import matplotlib.pyplot as plt\n"
        "lines = plt.plot([1, 2])\n"
        "print(mpl.is_interactive(), mpl.colors.to_hex(lines[0].get_color()))")
    assert text(first).split() == ['True', 'True']
    # a matplotlib figure made after a quail plot is displayed as well, in
    # matplotlib's own first color
    assert len(images(second)) == 1
    assert text(second).split() == ['True', '#1f77b4']


def test_saving_a_plot_in_a_kernel_keeps_later_plots_displayed(run_cells, tmp_path):
    first, second = run_cells(
        "import quail\n"
        "egg = quail.load_example_data('automatic')\n"
        "ax = egg.analyze('spc').plot(save_path='spc.pdf')",
        "ax = egg.analyze('pfr').plot()")
    assert (tmp_path / 'spc.pdf').stat().st_size > 0
    assert len(images(second)) == 1
