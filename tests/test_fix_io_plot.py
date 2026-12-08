"""Tests for quail.plot on real example data (Agg backend, real figures)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

import quail


@pytest.fixture(scope='module')
def egg():
    return quail.load_example_data('automatic').crack(subjects=list(range(6)))


@pytest.fixture(scope='module')
def halves(egg):
    """Lists grouped into two named conditions."""
    return ['early'] * 4 + ['late'] * 4


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


# item 16 --------------------------------------------------------------------

def test_lagcrp_legend_is_drawn(egg, halves):
    fegg = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, legend=True)
    legend = ax.get_legend()
    assert legend is not None
    assert sorted(t.get_text() for t in legend.get_texts()) == ['early', 'late']
    assert legend.get_title().get_text() == 'List'


def test_lagcrp_legend_drawn_by_default_for_several_groups(egg, halves):
    fegg = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax)
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ['early', 'late']


def test_lagcrp_legend_false_and_single_group(egg, halves):
    fegg = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, legend=False)
    assert ax.get_legend() is None

    one = egg.analyze('lagcrp', listgroup=['all'] * 8)
    fig, ax = plt.subplots()
    quail.plot(one, ax=ax)
    assert ax.get_legend() is None


def test_lagcrp_subject_legend(egg):
    fegg = egg.analyze('lagcrp', listgroup=['all'] * 8,
                       subjgroup=['a', 'a', 'a', 'b', 'b', 'b'])
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_type='subject', subjname='Group',
               subjgroup=['a', 'b'], legend=True)
    legend = ax.get_legend()
    assert sorted(t.get_text() for t in legend.get_texts()) == ['a', 'b']
    assert legend.get_title().get_text() == 'Group'


def test_lagcrp_default_xlim_comes_from_the_data(egg, halves):
    full = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(full, ax=ax)
    # the default limits span the lags the analysis returned values for
    finite = full.data.columns[full.data.notna().any(axis=0)]
    assert min(finite) == -max(finite) and max(finite) >= 15
    assert ax.get_xlim() == (float(min(finite)), float(max(finite)))

    narrow = egg.analyze('lagcrp', listgroup=halves, ts=3)
    fig, ax = plt.subplots()
    quail.plot(narrow, ax=ax)
    assert ax.get_xlim() == (-3.0, 3.0)


def test_lagcrp_user_xlim_wins(egg, halves):
    fegg = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, xlim=(-5, 5))
    assert ax.get_xlim() == (-5.0, 5.0)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, xlim=[-2, 8], ylim=[0, 0.5])
    assert ax.get_xlim() == (-2.0, 8.0)
    assert ax.get_ylim() == (0.0, 0.5)


def test_lagcrp_lines_do_not_cross_lag_zero(egg, halves):
    fegg = egg.analyze('lagcrp', listgroup=halves)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax)
    xs = [line.get_xdata() for line in ax.get_lines() if len(line.get_xdata()) > 1]
    assert len(xs) == 4  # two conditions, negative and positive lags
    for x in xs:
        assert (np.asarray(x) < 0).all() or (np.asarray(x) > 0).all()


# item 17 --------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'lagcrp', 'fingerprint'])
def test_plotting_a_subset_leaves_the_fried_egg_unchanged(egg, halves, analysis):
    fegg = egg.analyze(analysis, listgroup=halves)
    before = fegg.data.copy(deep=True)
    data_object = fegg.data

    quail.plot(fegg, listconds=['late'])
    assert fegg.data is data_object
    pd.testing.assert_frame_equal(fegg.data, before)
    plt.close('all')

    quail.plot(fegg, subjconds=[1, 3], listconds='early')
    assert fegg.data is data_object
    pd.testing.assert_frame_equal(fegg.data, before)
    assert fegg.data.shape[0] == 12


def test_subset_plot_shows_only_the_subset(egg, halves):
    fegg = egg.analyze('spc', listgroup=halves)
    fig, axes = plt.subplots(1, 2)
    quail.plot(fegg, ax=axes[0], legend=True)
    quail.plot(fegg, ax=axes[1], listconds=['late'], legend=True)
    assert sorted(t.get_text() for t in axes[0].get_legend().get_texts()) == ['early', 'late']
    assert [t.get_text() for t in axes[1].get_legend().get_texts()] == ['late']
    # the subset can be followed by the full plot again
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, legend=True)
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ['early', 'late']


# item 18 --------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'lagcrp', 'fingerprint'])
def test_plot_does_not_change_the_global_palette(egg, halves, analysis):
    with sns.axes_style(), sns.color_palette('deep'):
        cycle_before = matplotlib.rcParams['axes.prop_cycle']
        palette_before = sns.color_palette()
        quail.plot(egg.analyze(analysis, listgroup=halves))
        assert matplotlib.rcParams['axes.prop_cycle'] == cycle_before
        assert sns.color_palette() == palette_before
        fig, ax = plt.subplots()
        line, = ax.plot([0, 1], [0, 1])
        assert matplotlib.colors.to_rgb(line.get_color()) == palette_before[0]


def _rgb(color):
    return tuple(np.round(matplotlib.colors.to_rgb(color), 4))


def test_figures_still_use_viridis(egg, halves):
    # two groups get two colors spread over the palette (changed in
    # 0.3.0 at the maintainer's request: the first two of six were hard
    # to tell apart)
    viridis = [_rgb(c) for c in sns.color_palette('viridis', 2)]

    fig, ax = plt.subplots()
    quail.plot(egg.analyze('spc', listgroup=halves), ax=ax)
    assert [_rgb(l.get_color()) for l in ax.get_lines()[:2]] == viridis[:2]

    fig, ax = plt.subplots()
    quail.plot(egg.analyze('lagcrp', listgroup=halves), ax=ax)
    colors = {_rgb(l.get_color()) for l in ax.get_lines() if len(l.get_xdata()) > 1}
    assert colors == set(viridis[:2])

    fig, ax = plt.subplots()
    quail.plot(egg.analyze('accuracy', listgroup=halves), ax=ax)
    bars = [p for p in ax.patches if p.get_height() > 0]
    assert len(bars) == 2
    # seaborn desaturates bar colours slightly (saturation=.75)
    expected = [_rgb(sns.desaturate(c, .75)) for c in sns.color_palette('viridis', 2)]
    assert [_rgb(b.get_facecolor()) for b in bars] == expected


def test_user_palette_is_passed_through(egg, halves):
    fig, ax = plt.subplots()
    quail.plot(egg.analyze('spc', listgroup=halves), ax=ax,
               palette=['#ff0000', '#0000ff'])
    assert [_rgb(l.get_color()) for l in ax.get_lines()[:2]] == [(1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]


# item 19 --------------------------------------------------------------------

def test_titles_and_limits_go_to_the_axes_passed_in(egg, halves):
    spc = egg.analyze('spc', listgroup=halves)
    lagcrp = egg.analyze('lagcrp', listgroup=halves)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    untouched = (axes[1].get_xlim(), axes[1].get_ylim())

    # draw on the LEFT axes while the right one is matplotlib's current axes
    plt.sca(axes[1])
    returned = quail.plot(spc, ax=axes[0], title='Serial position',
                          xlim=[0, 10], ylim=[0, 0.9])
    assert returned is axes[0]
    assert axes[0].get_title() == 'Serial position'
    assert axes[0].get_xlim() == (0.0, 10.0)
    assert axes[0].get_ylim() == (0.0, 0.9)
    assert axes[1].get_title() == ''
    assert (axes[1].get_xlim(), axes[1].get_ylim()) == untouched
    assert len(axes[1].get_lines()) == 0

    plt.sca(axes[0])
    returned = quail.plot(lagcrp, ax=axes[1], title='Lag-CRP',
                          xlim=[-6, 6], ylim=[0, 0.4])
    assert returned is axes[1]
    assert axes[1].get_title() == 'Lag-CRP'
    assert axes[1].get_xlim() == (-6.0, 6.0)
    assert axes[1].get_ylim() == (0.0, 0.4)
    assert axes[0].get_title() == 'Serial position'
    assert axes[0].get_xlim() == (0.0, 10.0)
    assert axes[0].get_ylim() == (0.0, 0.9)
    assert len(fig.axes) == 2


def test_save_path_saves_the_figure_of_the_axes(egg, halves, tmp_path):
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()   # fig2 is now the current figure
    path = tmp_path / 'spc.png'
    quail.plot(egg.analyze('spc', listgroup=halves), ax=ax1, title='saved one',
               save_path=str(path))
    assert path.exists() and path.stat().st_size > 5000
    empty = tmp_path / 'empty.png'
    fig2.savefig(str(empty))
    # an empty figure is much smaller than one with the curves drawn on it
    assert path.stat().st_size > 1.5 * empty.stat().st_size


# item 20 --------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ['accuracy', 'temporal', 'fingerprint',
                                      'spc', 'pfr', 'lagcrp'])
def test_invalid_plot_style_raises_value_error(egg, halves, analysis):
    fegg = egg.analyze(analysis, listgroup=halves)
    with pytest.raises(ValueError) as err:
        quail.plot(fegg, plot_style='pie')
    for option in ['bar', 'violin', 'swarm']:
        assert option in str(err.value)
    assert 'pie' in str(err.value)


@pytest.mark.parametrize('analysis', ['accuracy', 'temporal', 'fingerprint',
                                      'spc', 'pfr', 'lagcrp'])
def test_invalid_plot_type_raises_value_error(egg, halves, analysis):
    fegg = egg.analyze(analysis, listgroup=halves)
    with pytest.raises(ValueError) as err:
        quail.plot(fegg, plot_type='nonsense')
    for option in ['list', 'subject']:
        assert option in str(err.value)
    assert 'nonsense' in str(err.value)


@pytest.mark.parametrize('analysis', ['spc', 'pfr', 'lagcrp'])
def test_split_is_rejected_for_line_plots(egg, halves, analysis):
    fegg = egg.analyze(analysis, listgroup=halves)
    with pytest.raises(ValueError, match="'list', 'subject'"):
        quail.plot(fegg, plot_type='split')


@pytest.mark.parametrize('plot_style', ['bar', 'violin', 'swarm'])
@pytest.mark.parametrize('plot_type', ['list', 'subject', 'split'])
@pytest.mark.parametrize('analysis', ['accuracy', 'temporal', 'fingerprint'])
def test_every_valid_style_and_type_draws(egg, halves, analysis, plot_style, plot_type):
    fegg = egg.analyze(analysis, listgroup=halves)
    fig, ax = plt.subplots()
    out = quail.plot(fegg, ax=ax, plot_style=plot_style, plot_type=plot_type)
    assert out is ax
    assert len(ax.patches) + len(ax.collections) + len(ax.lines) > 0
    expected = {'accuracy': 'Accuracy', 'temporal': 'Temporal clustering score',
                'fingerprint': 'Clustering score'}[analysis]
    assert ax.get_ylabel() == expected


@pytest.mark.parametrize('plot_type', ['list', 'subject'])
@pytest.mark.parametrize('analysis', ['spc', 'pfr', 'pnr', 'lagcrp'])
def test_every_valid_type_draws_lines(egg, halves, analysis, plot_type):
    kwargs = {'position': 1} if analysis == 'pnr' else {}
    fegg = egg.analyze(analysis, listgroup=halves, **kwargs)
    fig, ax = plt.subplots()
    out = quail.plot(fegg, ax=ax, plot_type=plot_type)
    assert out is ax
    assert len([l for l in ax.get_lines() if len(l.get_xdata()) > 1]) >= 1
