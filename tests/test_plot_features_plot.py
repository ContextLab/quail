"""Tests for the quail.plot features of issues #84, #50, #51, #43 and #45:
errors for unknown keywords, lists and nested lists of results with
per-panel keywords, plot_type='grid' and plot_style='kde'. Real example data,
real figures (Agg backend)."""
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
import seaborn as sns
from matplotlib.colors import to_rgb

import quail

N_SUBJECTS = 7
FEATURES = ['color', 'location', 'category', 'firstLetter', 'size',
            'wordLength', 'temporal']
# color and location have the same value for every item of a list, so they
# score exactly 0.5 on every list: a density of them has no width and
# seaborn draws no curve for them
VARYING = [f for f in FEATURES if f not in ('color', 'location')]


@pytest.fixture(scope='module')
def egg():
    return quail.load_example_data('automatic').crack(
        subjects=list(range(N_SUBJECTS)))


@pytest.fixture(scope='module')
def halves():
    """Lists grouped into two named conditions."""
    return ['early'] * 4 + ['late'] * 4


@pytest.fixture(scope='module')
def grouped(egg, halves):
    """Every analysis, with the lists in two groups."""
    return {a: egg.analyze(a, listgroup=halves)
            for a in ['accuracy', 'spc', 'pfr', 'lagcrp', 'fingerprint',
                      'temporal']}


@pytest.fixture(scope='module')
def ungrouped(egg):
    """Every analysis, with one row per subject and list."""
    return {a: egg.analyze(a)
            for a in ['accuracy', 'spc', 'pfr', 'lagcrp', 'fingerprint',
                      'temporal']}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def drawn_lines(ax):
    return [l for l in ax.get_lines() if len(l.get_xdata()) > 1]


# A. issue #84: unknown keyword arguments -------------------------------------

@pytest.mark.parametrize('analysis, plot_style, function', [
    ('spc', None, 'seaborn.lineplot'),
    ('pfr', None, 'seaborn.lineplot'),
    ('lagcrp', None, 'seaborn.lineplot'),
    ('accuracy', None, 'seaborn.barplot'),
    ('temporal', 'violin', 'seaborn.violinplot'),
    ('accuracy', 'swarm', 'seaborn.swarmplot'),
    ('fingerprint', None, 'seaborn.violinplot'),
    ('fingerprint', 'bar', 'seaborn.barplot'),
    ('fingerprint', 'kde', 'seaborn.kdeplot'),
])
def test_unknown_keyword_raises_a_type_error_that_explains(grouped, analysis,
                                                           plot_style, function):
    with pytest.raises(TypeError) as err:
        quail.plot(grouped[analysis], plot_style=plot_style, foo=1)
    message = str(err.value)
    assert "unexpected keyword argument 'foo'" in message
    # quail.plot's own arguments are listed ...
    for own in ['subjgroup', 'listconds', 'plot_type', 'plot_style', 'title',
                'legend', 'xlim', 'ylim', 'save_path', 'ax', 'ncols',
                'figsize']:
        assert own in message
    # ... and where the others go
    assert 'passed to ' + function in message
    assert 'matplotlib' in message
    # the figure that quail.plot made for the failed plot is closed
    assert plt.get_fignums() == []


def test_unknown_keyword_is_named_among_valid_ones(grouped):
    with pytest.raises(TypeError) as err:
        quail.plot(grouped['spc'], linewidth=3, not_an_argument=True,
                   palette='magma')
    message = str(err.value)
    assert "unexpected keyword argument 'not_an_argument'" in message
    assert "'linewidth'" not in message.split('quail.plot\'s own')[0]
    assert '(here: linewidth, not_an_argument, palette)' in message


def test_keyword_that_quail_sets_itself_is_explained(grouped):
    with pytest.raises(TypeError) as err:
        quail.plot(grouped['spc'], x='Position')
    assert "cannot pass 'x'" in str(err.value)
    assert 'seaborn.lineplot' in str(err.value)
    assert plt.get_fignums() == []


def test_failed_plot_is_removed_from_the_axes_passed_in(grouped):
    fig, ax = plt.subplots()
    line, = ax.plot([0, 1], [0, 1])
    with pytest.raises(TypeError):
        quail.plot(grouped['lagcrp'], ax=ax, foo=1)
    # the caller's figure is still open, and holds only what it held before
    assert plt.get_fignums() == [fig.number]
    assert ax.get_lines() == [line]
    assert len(ax.collections) == 0 and len(ax.patches) == 0

    # and the existing figure used by default is not closed either
    with pytest.raises(TypeError):
        quail.plot(grouped['accuracy'], foo=1)
    assert plt.get_fignums() == [fig.number]
    assert ax.get_lines() == [line] and len(ax.patches) == 0


def test_errors_that_are_not_about_keywords_are_not_rewritten(grouped):
    with pytest.raises(ValueError) as err:
        quail.plot(grouped['spc'], palette='not a palette')
    assert 'quail.plot' not in str(err.value)


@pytest.mark.parametrize('analysis, kwargs', [
    ('spc', dict(palette='magma')),
    ('spc', dict(linewidth=4)),
    ('spc', dict(errorbar='sd')),
    ('spc', dict(errorbar=None, alpha=0.5, linestyle='--')),
    ('lagcrp', dict(errorbar=('ci', 68), marker='o')),
    ('accuracy', dict(errorbar='sd', alpha=0.5, edgecolor='k')),
    ('fingerprint', dict(palette='magma', linewidth=2, inner='quartile')),
    ('temporal', dict(palette=['red', 'blue'])),
])
def test_seaborn_and_matplotlib_keywords_still_work_silently(grouped, analysis,
                                                             kwargs):
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = quail.plot(grouped[analysis], ax=ax, **kwargs)
    assert out is ax
    assert len(ax.lines) + len(ax.patches) + len(ax.collections) > 0


def test_valid_keywords_reach_the_artists(grouped):
    fig, ax = plt.subplots()
    quail.plot(grouped['spc'], ax=ax, linewidth=4, alpha=0.5, errorbar=None)
    lines = drawn_lines(ax)
    assert len(lines) == 2
    assert all(l.get_linewidth() == 4 and l.get_alpha() == 0.5 for l in lines)
    # errorbar=None: no confidence bands
    assert len(ax.collections) == 0

    fig, ax = plt.subplots()
    quail.plot(grouped['temporal'], ax=ax, palette=['red', 'blue'])
    colors = [to_rgb(p.get_facecolor()) for p in ax.patches
              if p.get_height() > 0]
    # barplot desaturates the fill a little: red and blue stay recognisable
    assert colors[0][0] > 0.6 and colors[0][2] < 0.4
    assert colors[1][2] > 0.6 and colors[1][0] < 0.4


def test_errorbar_sd_gives_standard_deviation_bars(grouped):
    fegg = grouped['accuracy']
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, errorbar='sd')
    early = fegg.data.xs('early', level=1)[0]
    bar = sorted(drawn_lines(ax), key=lambda l: l.get_xdata()[0])[0]
    low, high = sorted(bar.get_ydata())
    assert low == pytest.approx(early.mean() - early.std())
    assert high == pytest.approx(early.mean() + early.std())


def test_ci_is_translated_to_errorbar_with_a_deprecation_warning(grouped):
    fegg = grouped['accuracy']
    fig, (ax1, ax2) = plt.subplots(1, 2)
    with pytest.warns(DeprecationWarning, match="errorbar='sd'") as caught:
        quail.plot(fegg, ax=ax1, ci='sd')
    # only quail's warning: seaborn's own ci warning is not triggered
    assert len(caught) == 1
    quail.plot(fegg, ax=ax2, errorbar='sd')
    for old, new in zip(drawn_lines(ax1), drawn_lines(ax2)):
        assert np.allclose(old.get_ydata(), new.get_ydata())

    fig, ax = plt.subplots()
    with pytest.warns(DeprecationWarning, match="errorbar=None"):
        quail.plot(grouped['spc'], ax=ax, ci=None)
    assert len(ax.collections) == 0

    fig, ax = plt.subplots()
    with pytest.warns(DeprecationWarning, match=r"errorbar=\('ci', 68\)"):
        quail.plot(grouped['spc'], ax=ax, ci=68)
    assert len(ax.collections) == 2


def test_ci_together_with_errorbar_or_for_other_styles_is_an_error(grouped):
    with pytest.raises(TypeError, match='both ci= and errorbar='):
        quail.plot(grouped['spc'], ci=95, errorbar='sd')
    # violins have no error bars: ci is an unknown keyword there
    with pytest.raises(TypeError, match="unexpected keyword argument 'ci'"):
        quail.plot(grouped['fingerprint'], ci=95)


def test_docstring_names_the_seaborn_functions_and_errorbar():
    doc = quail.plot.__doc__
    for name in ['seaborn.lineplot', 'seaborn.barplot', 'seaborn.violinplot',
                 'seaborn.swarmplot', 'seaborn.kdeplot', "errorbar='sd'",
                 'DeprecationWarning']:
        assert name in doc


# E. show is accepted and does nothing ----------------------------------------

@pytest.mark.parametrize('show', [True, False])
def test_show_is_accepted_and_changes_nothing(grouped, show):
    fig, ax = plt.subplots()
    out = quail.plot(grouped['spc'], ax=ax, show=show)
    assert out is ax and len(drawn_lines(ax)) == 2
    assert plt.get_fignums() == [fig.number]


# B. issues #50 and #51: lists and nested lists -------------------------------

def test_list_of_results_draws_one_row_of_panels(grouped):
    results = [grouped['spc'], grouped['pfr'], grouped['lagcrp']]
    axes = quail.plot(results, title=['SPC', 'PFR', 'Lag-CRP'])
    assert isinstance(axes, np.ndarray) and axes.shape == (3,)
    fig = axes[0].figure
    assert plt.get_fignums() == [fig.number]
    assert fig.axes == list(axes)
    assert [ax.get_title() for ax in axes] == ['SPC', 'PFR', 'Lag-CRP']
    assert [ax.get_ylabel() for ax in axes] == [
        'Proportion recalled', 'Probability of recall: position 0',
        'Conditional response probability']
    # one row: same height, left to right
    tops = [ax.get_position().y1 for ax in axes]
    lefts = [ax.get_position().x0 for ax in axes]
    assert max(tops) - min(tops) < 0.02 and lefts == sorted(lefts)
    # each panel holds its own data
    assert len(drawn_lines(axes[0])) == 2
    assert len(drawn_lines(axes[2])) == 4
    spc_early = grouped['spc'].data.xs('early', level=1).mean().values
    assert any(np.allclose(l.get_ydata(), spc_early)
               for l in drawn_lines(axes[0]))


def test_single_result_still_returns_one_axes(grouped):
    out = quail.plot(grouped['spc'])
    assert isinstance(out, matplotlib.axes.Axes)
    assert out is plt.gca()


def test_nested_list_draws_a_grid(egg, halves):
    eggs = [egg.crack(subjects=[0, 1, 2]), egg.crack(subjects=[3, 4, 5, 6])]
    # the nested list of issue #51: one row per egg, one column per analysis
    results = [[e.analyze(analysis, listgroup=halves)
                for analysis in ['accuracy', 'spc']] for e in eggs]
    axes = quail.plot(results, title=[['acc A', 'spc A'], ['acc B', 'spc B']])
    assert axes.shape == (2, 2)
    assert [[ax.get_title() for ax in row] for row in axes] == [
        ['acc A', 'spc A'], ['acc B', 'spc B']]
    for row in axes:
        assert row[0].get_ylabel() == 'Accuracy'
        assert row[1].get_ylabel() == 'Proportion recalled'
    # rows are rows of the figure
    assert axes[0, 0].get_position().y0 > axes[1, 0].get_position().y1
    assert axes[0, 0].get_position().x1 < axes[0, 1].get_position().x0
    # each row shows its own egg
    for (acc, spc), row in zip(results, axes):
        heights = sorted(p.get_height() for p in row[0].patches
                         if p.get_height() > 0)
        assert np.allclose(heights, sorted(acc.data.groupby(level=1)[0].mean()))


def test_ragged_nested_list_hides_the_unused_panels(grouped):
    axes = quail.plot([[grouped['spc'], grouped['pfr']], [grouped['accuracy']]])
    assert axes.shape == (2, 2)
    assert [[ax.get_visible() for ax in row] for row in axes] == [
        [True, True], [True, False]]
    assert len(axes[1, 1].lines) == 0


def test_scalar_keywords_apply_to_every_panel(grouped):
    axes = quail.plot([grouped['spc'], grouped['pfr']], title='both',
                      legend=False, linewidth=3, ylim=[0, 1], xlim=(0, 10))
    for ax in axes:
        assert ax.get_title() == 'both'
        assert ax.get_legend() is None
        assert all(l.get_linewidth() == 3 for l in drawn_lines(ax))
        assert ax.get_ylim() == (0, 1) and ax.get_xlim() == (0, 10)


def test_per_panel_keywords_including_seaborn_ones(grouped):
    axes = quail.plot([grouped['spc'], grouped['pfr']],
                      legend=[True, False], linewidth=[1, 5],
                      plot_type=['list', 'subject'])
    assert axes[0].get_legend() is not None and axes[1].get_legend() is None
    assert all(l.get_linewidth() == 1 for l in drawn_lines(axes[0]))
    assert all(l.get_linewidth() == 5 for l in drawn_lines(axes[1]))
    assert len(drawn_lines(axes[0])) == 2
    assert len(drawn_lines(axes[1])) == N_SUBJECTS


def test_list_valued_keywords_follow_the_documented_rule(grouped):
    results = [grouped['spc'], grouped['pfr']]
    # a plain pair is one ylim for every panel, even with two panels
    axes = quail.plot(results, ylim=[0.25, 0.75])
    assert [ax.get_ylim() for ax in axes] == [(0.25, 0.75), (0.25, 0.75)]
    # a list of pairs is one ylim per panel; None keeps the default
    default = axes[1].get_xlim()
    axes = quail.plot(results, ylim=[[0, 1], [0, 0.5]], xlim=[[2, 8], None])
    assert [ax.get_ylim() for ax in axes] == [(0, 1), (0, 0.5)]
    assert axes[0].get_xlim() == (2, 8) and axes[1].get_xlim() == default
    # the same for the conditions to plot ...
    axes = quail.plot(results, listconds=['late'], legend=True)
    for ax in axes:
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['late']
    axes = quail.plot(results, listconds=[['early'], ['early', 'late']],
                      subjconds=[[0, 1], [2, 3]], legend=True)
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == ['early']
    assert [t.get_text() for t in axes[1].get_legend().get_texts()] == [
        'early', 'late']
    # ... and for a palette given as a list of colors
    axes = quail.plot(results, palette=['red', 'blue'], errorbar=None)
    for ax in axes:
        assert [to_rgb(l.get_color()) for l in drawn_lines(ax)] == [
            to_rgb('red'), to_rgb('blue')]
    axes = quail.plot(results, palette=[['red', 'blue'], ['green', 'black']],
                      errorbar=None)
    assert [to_rgb(l.get_color()) for l in drawn_lines(axes[1])] == [
        to_rgb('green'), to_rgb('black')]


def test_per_panel_limits_in_a_nested_list(grouped):
    results = [[grouped['spc'], grouped['pfr']],
               [grouped['pfr'], grouped['spc']]]
    axes = quail.plot(results, ylim=[[[0, 1], [0, 0.5]], [[0, 0.25], None]],
                      xlim=[0, 5])
    assert axes[0, 0].get_ylim() == (0, 1)
    assert axes[0, 1].get_ylim() == (0, 0.5)
    assert axes[1, 0].get_ylim() == (0, 0.25)
    assert all(ax.get_xlim() == (0, 5) for ax in axes.ravel())


@pytest.mark.parametrize('keyword, value', [
    ('title', ['only one']),
    ('title', ['a', 'b', 'c']),
    ('title', [['a', 'b']]),
    ('linewidth', [1, 2, 3]),
    ('legend', [True]),
    ('ylim', [[0, 1]]),
    ('ylim', [[0, 1], [0, 1], [0, 1]]),
    ('ylim', [[0, 1], 0.5]),
    ('listconds', [['early'], ['late'], ['late']]),
])
def test_list_of_the_wrong_shape_names_the_keyword(grouped, keyword, value):
    with pytest.raises(ValueError) as err:
        quail.plot([grouped['spc'], grouped['pfr']], **{keyword: value})
    assert keyword + '=' in str(err.value)
    assert 'length 2' in str(err.value)
    # no half-made figure is left
    assert plt.get_fignums() == []


def test_nested_list_needs_nested_keywords(grouped):
    results = [[grouped['spc'], grouped['pfr']], [grouped['accuracy']]]
    with pytest.raises(ValueError, match='title=') as err:
        quail.plot(results, title=['a', 'b'])
    assert '2 x 1' in str(err.value)
    with pytest.raises(ValueError, match='ylim='):
        quail.plot(results, ylim=[[0, 1], [0, 1]])
    axes = quail.plot(results, title=[['a', 'b'], ['c']])
    assert axes[1, 0].get_title() == 'c'


def test_errors_inside_a_panel_close_the_figure(grouped):
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        quail.plot([grouped['spc'], grouped['pfr']], foo=1)
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match='kde'):
        quail.plot([grouped['accuracy'], grouped['spc']], plot_style='kde')
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match='grid'):
        quail.plot([grouped['accuracy'], grouped['spc']], plot_type='grid')
    assert plt.get_fignums() == []


def test_bad_lists_of_results(grouped):
    with pytest.raises(ValueError, match='empty'):
        quail.plot([])
    with pytest.raises(TypeError, match='list of FriedEggs'):
        quail.plot([grouped['spc'], [grouped['pfr']]])
    with pytest.raises(TypeError, match='list of FriedEggs'):
        quail.plot([grouped['spc'], 'spc'])


def test_axes_can_be_given_for_the_panels(grouped):
    fig, mine = plt.subplots(2, 2)
    results = [grouped['spc'], grouped['pfr']]
    axes = quail.plot(results, ax=mine[1])
    assert plt.get_fignums() == [fig.number]
    assert list(axes) == list(mine[1])
    assert all(len(drawn_lines(ax)) == 2 for ax in mine[1])
    assert all(len(ax.lines) == 0 for ax in mine[0])
    axes = quail.plot(results, ax=[mine[0, 0], mine[0, 1]])
    assert list(axes) == list(mine[0])
    # one axes for two panels cannot be right
    with pytest.raises(ValueError, match='one axes per panel'):
        quail.plot(results, ax=mine[0, 0])
    with pytest.raises(ValueError, match='ax='):
        quail.plot(results, ax=[mine[0, 0]])


def test_save_path_saves_the_whole_figure_once(grouped, tmp_path):
    path = tmp_path / 'panels.png'
    axes = quail.plot([grouped['spc'], grouped['pfr'], grouped['lagcrp']],
                      save_path=str(path), figsize=(12, 3))
    fig = axes[0].figure
    assert tuple(fig.get_size_inches()) == (12, 3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['panels.png']
    image = plt.imread(str(path))
    # the saved image is the whole (wide) figure, not one panel
    assert image.shape[1] == pytest.approx(12 * fig.dpi, abs=2)
    assert image.shape[0] == pytest.approx(3 * fig.dpi, abs=2)
    with pytest.raises(ValueError, match='save_path'):
        quail.plot([grouped['spc'], grouped['pfr']],
                   save_path=[str(tmp_path / 'a.png'), str(tmp_path / 'b.png')])


def test_panels_do_not_change_global_state(grouped):
    before = dict(matplotlib.rcParams)
    palette = sns.color_palette()
    quail.plot([[grouped['spc'], grouped['fingerprint']],
                [grouped['accuracy'], grouped['lagcrp']]])
    quail.plot(grouped['spc'], plot_type='grid')
    quail.plot(grouped['fingerprint'], plot_style='kde')
    assert dict(matplotlib.rcParams) == before
    assert sns.color_palette() == palette


# C. issue #43: plot_type='grid' ----------------------------------------------

@pytest.mark.parametrize('analysis', ['spc', 'pfr', 'pnr', 'lagcrp',
                                      'accuracy', 'fingerprint', 'temporal'])
@pytest.mark.parametrize('with_listgroup', [True, False])
def test_grid_draws_one_panel_per_subject(egg, halves, analysis,
                                          with_listgroup):
    kwargs = {'position': 1} if analysis == 'pnr' else {}
    if with_listgroup:
        kwargs['listgroup'] = halves
    fegg = egg.analyze(analysis, **kwargs)
    n_lines = 2 if with_listgroup else 8

    single = quail.plot(fegg)
    ylabel, xlabel = single.get_ylabel(), single.get_xlabel()
    plt.close('all')

    axes = quail.plot(fegg, plot_type='grid')
    assert isinstance(axes, np.ndarray) and axes.shape == (N_SUBJECTS,)
    fig = axes[0].figure
    assert plt.get_fignums() == [fig.number]
    # 7 subjects, 5 columns: 2 rows of 5 panels, 3 of them hidden
    assert len(fig.axes) == 10
    assert [ax.get_visible() for ax in fig.axes] == [True] * 7 + [False] * 3
    assert fig.axes[:N_SUBJECTS] == list(axes)
    assert [ax.get_title() for ax in axes] == [str(s) for s in range(N_SUBJECTS)]
    # shared y axis, one label per axis for the whole figure
    assert len(set(ax.get_ylim() for ax in axes)) == 1
    assert all(ax.get_shared_y_axes().joined(ax, axes[0]) for ax in axes)
    assert fig.get_supylabel() == ylabel and fig.get_supxlabel() == xlabel
    assert all(ax.get_ylabel() == '' and ax.get_xlabel() == '' for ax in axes)

    # every panel shows that subject's data
    for subject, ax in zip(range(N_SUBJECTS), axes):
        rows = fegg.data.loc[subject]
        if analysis in ['spc', 'pfr', 'pnr']:
            lines = drawn_lines(ax)
            assert len(lines) == n_lines
            for values in rows.values:
                assert any(np.allclose(l.get_ydata(), values) for l in lines)
        elif analysis == 'lagcrp':
            # negative and positive lags are separate lines
            assert len(drawn_lines(ax)) == 2 * n_lines
        else:
            heights = sorted(p.get_height() for p in ax.patches
                             if p.get_width() > 0 and p.get_height() > 0)
            expected = sorted(v for v in rows.values.ravel() if v > 0)
            assert np.allclose(heights, expected)


def test_grid_columns_and_figure_size_can_be_set(grouped):
    axes = quail.plot(grouped['spc'], plot_type='grid', ncols=3,
                      figsize=(9, 9))
    fig = axes[0].figure
    assert len(fig.axes) == 9 and tuple(fig.get_size_inches()) == (9, 9)
    assert axes[0].get_gridspec().get_geometry() == (3, 3)
    plt.close('all')
    # no more columns than subjects
    axes = quail.plot(grouped['spc'], plot_type='grid', ncols=50)
    assert axes[0].get_gridspec().get_geometry() == (1, N_SUBJECTS)
    with pytest.raises(ValueError, match='ncols'):
        quail.plot(grouped['spc'], plot_type='grid', ncols=0)


def test_grid_default_is_five_columns():
    egg = quail.load_example_data('automatic').crack(subjects=list(range(12)))
    axes = quail.plot(egg.analyze('accuracy'), plot_type='grid')
    assert axes.shape == (12,)
    assert axes[0].get_gridspec().get_geometry() == (3, 5)


def test_grid_has_one_legend_title_and_limits_for_the_figure(grouped):
    axes = quail.plot(grouped['spc'], plot_type='grid', title='Everyone',
                      ylim=[0, 1.5], xlim=[0, 10])
    fig = axes[0].figure
    assert fig.get_suptitle() == 'Everyone'
    assert all(ax.get_legend() is None for ax in axes)
    assert len(fig.legends) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ['early', 'late']
    assert fig.legends[0].get_title().get_text() == 'List'
    assert all(ax.get_ylim() == (0, 1.5) and ax.get_xlim() == (0, 10)
               for ax in axes)
    plt.close('all')
    axes = quail.plot(grouped['spc'], plot_type='grid', legend=False)
    assert axes[0].figure.legends == []


def test_grid_respects_subjconds_listconds_and_keywords(grouped, tmp_path):
    path = tmp_path / 'grid.png'
    axes = quail.plot(grouped['spc'], plot_type='grid', subjconds=[1, 3, 4],
                      listconds=['late'], linewidth=3, save_path=str(path))
    assert [ax.get_title() for ax in axes] == ['1', '3', '4']
    for subject, ax in zip([1, 3, 4], axes):
        lines = drawn_lines(ax)
        assert len(lines) == 1 and lines[0].get_linewidth() == 3
        assert np.allclose(lines[0].get_ydata(),
                           grouped['spc'].data.loc[(subject, 'late')].values)
    assert path.stat().st_size > 0


def test_grid_fingerprint_tick_labels_and_styles(ungrouped):
    axes = quail.plot(ungrouped['fingerprint'], plot_type='grid',
                      plot_style='violin', legend=False)
    fig = axes[0].figure
    fig.canvas.draw()
    bottom = axes[-1]
    labels = bottom.get_xticklabels()
    assert [t.get_text() for t in labels] == FEATURES
    # the feature names are turned so that they do not overlap
    assert all(t.get_rotation() == 90 for t in labels)
    boxes = [t.get_window_extent() for t in labels]
    assert all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:]))


def test_grid_errors(grouped):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='ax cannot be given'):
        quail.plot(grouped['spc'], plot_type='grid', ax=ax)
    plt.close('all')
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        quail.plot(grouped['spc'], plot_type='grid', foo=1)
    assert plt.get_fignums() == []
    with pytest.raises(ValueError, match='kde'):
        quail.plot(grouped['lagcrp'], plot_type='grid', plot_style='kde')
    assert plt.get_fignums() == []


# D. issue #45: plot_style='kde' ----------------------------------------------

def test_kde_fingerprint_draws_one_curve_per_feature(ungrouped):
    fegg = ungrouped['fingerprint']
    fig, ax = plt.subplots()
    out = quail.plot(fegg, ax=ax, plot_style='kde', plot_type='split')
    assert out is ax
    assert ax.get_xlabel() == 'Clustering score'
    assert ax.get_ylabel() == 'Density'
    lines = drawn_lines(ax)
    assert len(lines) == len(VARYING)
    # legend on by default, one entry per feature, in the data's order
    legend = ax.get_legend()
    assert legend.get_title().get_text() == 'Feature'
    assert [t.get_text() for t in legend.get_texts()] == FEATURES
    # x axis limited to the range of the scores
    assert ax.get_xlim() == pytest.approx((np.nanmin(fegg.data.values),
                                           np.nanmax(fegg.data.values)))
    # every curve is the density of one feature's scores: it covers exactly
    # the range of that feature's scores, in that feature's legend color
    for feature, handle in zip(FEATURES, legend.legend_handles):
        scores = fegg.data[feature].dropna()
        match = [l for l in lines
                 if to_rgb(l.get_color()) == to_rgb(handle.get_color())]
        if feature not in VARYING:
            assert len(match) == 0 and (scores == 0.5).all()
            continue
        assert len(match) == 1
        x, y = match[0].get_xdata(), match[0].get_ydata()
        assert x.min() == pytest.approx(scores.min())
        assert x.max() == pytest.approx(scores.max())
        assert np.all(y >= 0)
        # a density: the largest value is near where the scores are
        assert scores.min() <= x[np.argmax(y)] <= scores.max()
    # different features have different colors
    assert len(set(to_rgb(l.get_color()) for l in lines)) == len(VARYING)


def test_kde_fingerprint_shows_conditions_as_line_styles(grouped, egg, halves):
    fegg = grouped['fingerprint']
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde')
    lines = drawn_lines(ax)
    assert len(lines) == 2 * len(VARYING)
    assert sorted(l.get_linestyle() for l in lines) == (
        ['-'] * len(VARYING) + ['--'] * len(VARYING))
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == FEATURES + ['List', 'early', 'late']

    # only the conditions asked for
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde', listconds=['late'])
    assert len(drawn_lines(ax)) == len(VARYING)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == FEATURES
    late = fegg.data.xs('late', level=1)
    assert ax.get_xlim() == pytest.approx((np.nanmin(late.values),
                                           np.nanmax(late.values)))

    # subject groups
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde', plot_type='subject',
               subjname='Group', subjgroup=['a'] * 3 + ['b'] * 4)
    assert len(drawn_lines(ax)) == 2 * len(VARYING)
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == FEATURES + ['Group', 'a', 'b']

    # no legend if it is turned off
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde', legend=False)
    assert ax.get_legend() is None


@pytest.mark.parametrize('analysis, label', [
    ('accuracy', 'Accuracy'), ('temporal', 'Temporal clustering score')])
def test_kde_of_accuracy_and_temporal_scores(grouped, analysis, label):
    fegg = grouped[analysis]
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde')
    assert ax.get_xlabel() == label and ax.get_ylabel() == 'Density'
    assert len(drawn_lines(ax)) == 2
    legend = ax.get_legend()
    assert legend.get_title().get_text() == 'List'
    assert [t.get_text() for t in legend.get_texts()] == ['early', 'late']
    assert ax.get_xlim() == pytest.approx((fegg.data[0].min(),
                                           fegg.data[0].max()))

    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, plot_style='kde', plot_type='split',
               subjname='Group', subjgroup=['a'] * 3 + ['b'] * 4)
    assert len(drawn_lines(ax)) == 4
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == ['early', 'late', 'Group', 'a', 'b']


def test_kde_keywords_and_palette(grouped):
    fig, ax = plt.subplots()
    quail.plot(grouped['accuracy'], ax=ax, plot_style='kde',
               palette=['red', 'blue'], linewidth=3, fill=True, alpha=0.3,
               bw_adjust=0.5)
    # filled curves are collections
    assert len(ax.collections) == 2
    colors = [to_rgb(c.get_facecolor()[0]) for c in ax.collections]
    assert sorted(colors) == sorted([to_rgb('red'), to_rgb('blue')])
    handles = ax.get_legend().legend_handles
    assert [to_rgb(h.get_color()) for h in handles] == [to_rgb('red'),
                                                        to_rgb('blue')]
    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'") as err:
        quail.plot(grouped['accuracy'], ax=ax, plot_style='kde', foo=1)
    assert 'seaborn.kdeplot' in str(err.value)
    # the failed plot added nothing to the axes
    assert len(ax.collections) == 2 and len(ax.lines) == 0


@pytest.mark.parametrize('analysis', ['spc', 'pfr', 'pnr', 'lagcrp'])
def test_kde_is_rejected_for_curves_over_positions(egg, halves, analysis):
    kwargs = {'position': 1} if analysis == 'pnr' else {}
    fegg = egg.analyze(analysis, listgroup=halves, **kwargs)
    with pytest.raises(ValueError) as err:
        quail.plot(fegg, plot_style='kde')
    assert 'kde' in str(err.value) and analysis in str(err.value)
    assert plt.get_fignums() == []


def test_kde_in_a_grid_draws_each_subjects_density(ungrouped):
    fegg = ungrouped['fingerprint']
    with warnings.catch_warnings():
        # seaborn warns about (and skips) features on which a subject has
        # the same score in every list
        warnings.filterwarnings('ignore', message='Dataset has 0 variance')
        axes = quail.plot(fegg, plot_type='grid', plot_style='kde', ncols=4)
    assert axes.shape == (N_SUBJECTS,)
    fig = axes[0].figure
    assert fig.get_supxlabel() == 'Clustering score'
    assert fig.get_supylabel() == 'Density'
    assert [t.get_text() for t in fig.legends[0].get_texts()] == FEATURES
    for subject, ax in zip(range(N_SUBJECTS), axes):
        rows = fegg.data.loc[subject]
        varying = [f for f in FEATURES if rows[f].std() > 0]
        assert len(drawn_lines(ax)) == len(varying) > 0
    # the shared x axis spans the curves of every panel
    xdata = np.concatenate([l.get_xdata() for ax in axes for l in ax.lines])
    assert axes[0].get_xlim() == pytest.approx((xdata.min(), xdata.max()))

    plt.close('all')
    acc = ungrouped['accuracy']
    axes = quail.plot(acc, plot_type='grid', plot_style='kde')
    for subject, ax in zip(range(N_SUBJECTS), axes):
        lines = drawn_lines(ax)
        assert len(lines) == 1
        assert lines[0].get_xdata().min() == pytest.approx(acc.data.loc[subject][0].min())


def test_default_figure_sizes_fit_a_notebook(egg, grouped, tmp_path):
    plt.close('all')
    # a single plot with no figure open: a new 5 x 3.5 inch figure
    ax = quail.plot(grouped['spc'])
    assert tuple(ax.figure.get_size_inches()) == (5, 3.5)
    plt.close('all')
    # a list of results: 3.4 x 2.8 inches per panel
    axes = quail.plot([grouped['spc'], grouped['pfr'], grouped['lagcrp']])
    assert tuple(axes[0].figure.get_size_inches()) == pytest.approx((10.2, 2.8))
    axes = quail.plot([[grouped['spc'], grouped['pfr']],
                       [grouped['lagcrp'], grouped['spc']]])
    assert tuple(axes[0, 0].figure.get_size_inches()) == pytest.approx((6.8, 5.6))
    # plot_type='grid': 1.9 x 1.6 inches per panel plus 0.5 x 0.6
    fegg = egg.analyze('spc')
    n = len(fegg.data.index.levels[0])
    axes = quail.plot(fegg, plot_type='grid', ncols=2)
    rows = -(-n // 2)
    assert tuple(axes[0].figure.get_size_inches()) == pytest.approx(
        (1.9 * 2 + 0.5, 1.6 * rows + 0.6))
    plt.close('all')
    # the saved file has the default size too
    path = tmp_path / 'spc.png'
    ax = quail.plot(grouped['spc'], save_path=str(path))
    image = plt.imread(str(path))
    assert image.shape[1] == pytest.approx(5 * ax.figure.dpi, abs=2)
    plt.close('all')


def test_explicit_figsize_is_respected(egg, grouped):
    plt.close('all')
    ax = quail.plot(grouped['spc'], figsize=(7, 2))
    assert tuple(ax.figure.get_size_inches()) == (7, 2)
    # figsize makes a new figure even when one is open
    ax2 = quail.plot(grouped['pfr'], figsize=(3, 3))
    assert ax2.figure is not ax.figure
    assert tuple(ax2.figure.get_size_inches()) == (3, 3)
    # with a figure open and no figsize, the current axes are used
    ax3 = quail.plot(grouped['lagcrp'])
    assert ax3 is ax2
    plt.close('all')
    # a given ax keeps the size of its figure
    fig, mine = plt.subplots(figsize=(8, 6))
    assert quail.plot(grouped['spc'], ax=mine, figsize=(2, 2)) is mine
    assert tuple(fig.get_size_inches()) == (8, 6)
    axes = quail.plot([grouped['spc'], grouped['pfr']], figsize=(9, 3))
    assert tuple(axes[0].figure.get_size_inches()) == (9, 3)
    axes = quail.plot(egg.analyze('spc'), plot_type='grid', figsize=(6, 4))
    assert tuple(axes[0].figure.get_size_inches()) == (6, 4)
    plt.close('all')


def test_failed_single_plot_closes_its_new_figure(grouped):
    plt.close('all')
    with pytest.raises(TypeError):
        quail.plot(grouped['spc'], not_a_keyword=1)
    assert plt.get_fignums() == []
