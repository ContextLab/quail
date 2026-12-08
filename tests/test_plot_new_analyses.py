"""Plots of accuracy by position group, custom analyses, precision and
distinctiveness, and list groups given to quail.plot for these and for
fingerprints.  Real example data throughout; the tests read the drawn axes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb

import quail

N_SUBJECTS = 7
POSGROUP = ['start'] * 3 + ['middle'] * 10 + ['end'] * 3
GROUPS = ['start', 'middle', 'end']
HALVES = ['early'] * 4 + ['late'] * 4
NATURAL = dict(features=['topics', 'temporal'],
               distance={'topics': 'correlation', 'temporal': 'euclidean'})


def n_recalled(egg):
    """Number of recalled words of one list."""
    return sum(isinstance(i, str) for i in egg.get_rec_items().values[0])


def recall_by_quarter(egg):
    """Proportion recalled in each quarter of one 16-word list."""
    spc = quail.analyze(egg, analysis='spc').data.values[0]
    return [np.mean(spc[i:i + 4]) for i in range(0, 16, 4)]


@pytest.fixture(scope='module')
def egg():
    return quail.load_example_data('automatic').crack(
        subjects=list(range(N_SUBJECTS)))


@pytest.fixture(scope='module')
def natural():
    return quail.load_example_data('naturalistic')


@pytest.fixture(scope='module')
def results(egg, natural):
    return {
        'posgroup': egg.analyze('accuracy', posgroup=POSGROUP),
        'posgroup_halves': egg.analyze('accuracy', posgroup=POSGROUP,
                                       listgroup=HALVES),
        'accuracy': egg.analyze('accuracy', listgroup=HALVES),
        'spc': egg.analyze('spc', listgroup=HALVES),
        'scalar': egg.analyze(n_recalled),
        'scalar_halves': egg.analyze(n_recalled, listgroup=HALVES),
        'sequence': egg.analyze(recall_by_quarter),
        'sequence_halves': egg.analyze(recall_by_quarter, listgroup=HALVES),
        'fingerprint': egg.analyze('fingerprint'),
        'fingerprint_halves': egg.analyze('fingerprint', listgroup=HALVES),
        'precision': natural.analyze('precision'),
        'distinctiveness': natural.analyze('distinctiveness'),
        'precision2': natural.analyze('precision', **NATURAL),
        'distinctiveness2': natural.analyze('distinctiveness', **NATURAL),
    }


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def tick_labels(ax):
    """The x tick labels that show some text."""
    ax.figure.canvas.draw()
    return [t.get_text() for t in ax.get_xticklabels() if t.get_text()]


def bar_heights(ax):
    """Heights of the bars, one row per hue level (container)."""
    return np.array([[bar.get_height() for bar in container]
                     for container in ax.containers])


def group_means(fegg, group):
    """Column means of the rows of one list group."""
    return fegg.data.xs(group, level=1).mean().values


def drawn_lines(ax):
    return [l for l in ax.get_lines() if len(l.get_xdata()) > 1]


def legend_labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


# 1. accuracy by position group ------------------------------------------------

def test_posgroup_accuracy_bars_by_group_and_list_group(results):
    fegg = results['posgroup_halves']
    assert list(fegg.data.columns) == GROUPS
    ax = quail.plot(fegg)
    assert ax.get_xlabel() == 'Position group'
    assert ax.get_ylabel() == 'Accuracy'
    assert tick_labels(ax) == GROUPS
    heights = bar_heights(ax)
    assert heights.shape == (2, 3)
    np.testing.assert_allclose(heights[0], group_means(fegg, 'early'))
    np.testing.assert_allclose(heights[1], group_means(fegg, 'late'))
    assert legend_labels(ax) == ['early', 'late']
    assert ax.get_legend().get_title().get_text() == 'List'
    # the two list groups have different colours, the same in every group
    colours = [[to_rgb(bar.get_facecolor()) for bar in c] for c in ax.containers]
    assert len(set(colours[0])) == 1 and len(set(colours[1])) == 1
    assert colours[0][0] != colours[1][0]


def test_posgroup_order_follows_the_posgroup_argument(egg):
    fegg = egg.analyze('accuracy', posgroup=['z'] * 8 + ['a'] * 8,
                       listgroup=['all'] * 8)
    ax = quail.plot(fegg)
    assert tick_labels(ax) == ['z', 'a']
    heights = bar_heights(ax)
    np.testing.assert_allclose(heights[0], fegg.data.mean().values)
    # one list group: no legend unless asked for
    assert ax.get_legend() is None
    ax = quail.plot(fegg, legend=True, ax=plt.figure().gca())
    assert legend_labels(ax) == ['all']


def test_posgroup_subject_groups_are_the_hue(results):
    fegg = results['posgroup_halves']
    subjgroup = ['young'] * 3 + ['old'] * 4
    ax = quail.plot(fegg, plot_type='subject', subjgroup=subjgroup,
                    subjname='Age')
    assert tick_labels(ax) == GROUPS
    assert legend_labels(ax) == ['young', 'old']
    assert ax.get_legend().get_title().get_text() == 'Age'
    heights = bar_heights(ax)
    young = fegg.data.loc[[0, 1, 2]].mean().values
    old = fegg.data.loc[[3, 4, 5, 6]].mean().values
    np.testing.assert_allclose(heights[0], young)
    np.testing.assert_allclose(heights[1], old)


@pytest.mark.parametrize('style, artists', [
    ('violin', lambda ax: len(ax.collections) + len(ax.patches)),
    ('swarm', lambda ax: sum(len(c.get_offsets()) for c in ax.collections)),
])
def test_posgroup_violin_and_swarm(results, style, artists):
    fegg = results['posgroup_halves']
    ax = quail.plot(fegg, plot_style=style)
    assert tick_labels(ax) == GROUPS
    assert ax.get_xlabel() == 'Position group'
    assert legend_labels(ax) == ['early', 'late']
    assert artists(ax) > 0
    if style == 'swarm':
        # one point per subject, list group and position group
        assert artists(ax) == fegg.data.size


def test_posgroup_kde_draws_a_curve_per_group_and_line_style_per_list_group(results):
    fegg = results['posgroup_halves']
    ax = quail.plot(fegg, plot_style='kde')
    assert ax.get_xlabel() == 'Accuracy' and ax.get_ylabel() == 'Density'
    lines = drawn_lines(ax)
    assert len(lines) == 6
    assert len(set(to_rgb(l.get_color()) for l in lines)) == 3
    assert len(set(l.get_linestyle() for l in lines)) == 2
    assert legend_labels(ax) == GROUPS + ['List', 'early', 'late']
    assert ax.get_legend().get_title().get_text() == 'Position group'


def test_posgroup_split_is_an_explained_error(results):
    with pytest.raises(ValueError, match="plot_type 'split' is not valid for "
                                         "accuracy by position group"):
        quail.plot(results['posgroup_halves'], plot_type='split')
    with pytest.raises(ValueError, match="plot_style 'pie' is not valid"):
        quail.plot(results['posgroup_halves'], plot_style='pie')
    assert plt.get_fignums() == []


def test_plain_accuracy_is_drawn_as_before(results):
    fegg = results['accuracy']
    ax = quail.plot(fegg)
    assert ax.get_xlabel() == 'List' and ax.get_ylabel() == 'Accuracy'
    assert tick_labels(ax) == ['early', 'late']
    assert ax.get_legend() is None
    heights = sorted(bar.get_height() for bar in ax.patches
                     if bar.get_height() > 0)
    expected = sorted([group_means(fegg, 'early')[0],
                       group_means(fegg, 'late')[0]])
    np.testing.assert_allclose(heights, expected)
    ax = quail.plot(fegg, plot_type='split', subjgroup=['a'] * 3 + ['b'] * 4,
                    ax=plt.figure().gca())
    assert tick_labels(ax) == ['a', 'b']
    assert legend_labels(ax) == ['early', 'late']


# 2. custom analyses ---------------------------------------------------------

def test_custom_scalar_is_drawn_like_accuracy(results):
    fegg = results['scalar_halves']
    assert fegg.analysis == 'custom' and fegg.data.shape[1] == 1
    ax = quail.plot(fegg)
    assert ax.get_ylabel() == 'n_recalled'
    assert ax.get_xlabel() == 'List'
    assert tick_labels(ax) == ['early', 'late']
    assert ax.get_legend() is None
    heights = [bar.get_height() for bar in ax.patches if bar.get_height() > 0]
    assert len(heights) == 2
    np.testing.assert_allclose(sorted(heights), sorted(
        [group_means(fegg, 'early')[0], group_means(fegg, 'late')[0]]))

    # exactly the bars of the accuracy plot of the same numbers
    def acc(e):
        return quail.analyze(e, analysis='accuracy').data.values[0, 0]
    return_acc = quail.plot(results['accuracy'], ax=plt.figure().gca())
    custom_acc = quail.plot(fegg.__class__(
        data=results['accuracy'].data, analysis='custom',
        meta={'analysis_function': acc.__name__}), ax=plt.figure().gca())
    np.testing.assert_allclose([b.get_height() for b in custom_acc.patches],
                               [b.get_height() for b in return_acc.patches])
    assert custom_acc.get_ylabel() == 'acc'


def test_custom_scalar_styles_and_types(results):
    fegg = results['scalar_halves']
    ax = quail.plot(fegg, plot_type='split', subjgroup=['a'] * 3 + ['b'] * 4)
    assert tick_labels(ax) == ['a', 'b']
    assert legend_labels(ax) == ['early', 'late']
    heights = bar_heights(ax)
    np.testing.assert_allclose(
        heights[0], [fegg.data.loc[[0, 1, 2]].xs('early', level=1).values.mean(),
                     fegg.data.loc[[3, 4, 5, 6]].xs('early', level=1).values.mean()])
    for style in ['violin', 'swarm']:
        ax = quail.plot(fegg, plot_style=style, ax=plt.figure().gca())
        assert ax.get_ylabel() == 'n_recalled'
        assert tick_labels(ax) == ['early', 'late']
    ax = quail.plot(fegg, plot_style='kde', ax=plt.figure().gca())
    assert ax.get_xlabel() == 'n_recalled' and ax.get_ylabel() == 'Density'
    assert len(drawn_lines(ax)) == 2
    assert legend_labels(ax) == ['early', 'late']


def test_custom_sequence_is_drawn_as_lines(results):
    fegg = results['sequence_halves']
    assert fegg.analysis == 'custom' and fegg.data.shape[1] == 4
    ax = quail.plot(fegg, errorbar=None)
    assert ax.get_ylabel() == 'recall_by_quarter'
    assert ax.get_xlabel() == 'Index'
    lines = drawn_lines(ax)
    assert len(lines) == 2
    for line, group in zip(lines, ['early', 'late']):
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2, 3])
        np.testing.assert_allclose(line.get_ydata(), group_means(fegg, group))
    assert legend_labels(ax) == ['early', 'late']
    assert tuple(ax.get_xlim()) == (0, 3)
    ticks = [t for t in ax.get_xticks() if 0 <= t <= 3]
    assert ticks == [0, 1, 2, 3]

    ax = quail.plot(fegg, xlabel='Quarter of the list', ax=plt.figure().gca())
    assert ax.get_xlabel() == 'Quarter of the list'
    assert ax.get_ylabel() == 'recall_by_quarter'

    ax = quail.plot(fegg, plot_type='subject', errorbar=None,
                    subjgroup=['a'] * 3 + ['b'] * 4, ax=plt.figure().gca())
    lines = drawn_lines(ax)
    assert len(lines) == 2 and legend_labels(ax) == ['a', 'b']
    np.testing.assert_allclose(lines[0].get_ydata(),
                               fegg.data.loc[[0, 1, 2]].mean().values)


def test_custom_sequence_rejects_styles_and_split(results):
    fegg = results['sequence_halves']
    for style in ['bar', 'violin', 'swarm', 'kde']:
        with pytest.raises(ValueError, match='not valid for custom'):
            quail.plot(fegg, plot_style=style)
    with pytest.raises(ValueError, match="plot_type 'split' is not valid"):
        quail.plot(fegg, plot_type='split')
    with pytest.raises(ValueError, match="plot_style 'pie' is not valid"):
        quail.plot(results['scalar_halves'], plot_style='pie')
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        quail.plot(fegg, nope=1)
    assert plt.get_fignums() == []


def test_custom_names_of_groups_and_reserved_names(results):
    fegg = results['sequence_halves']
    ax = quail.plot(fegg, listname='Half')
    assert ax.get_legend().get_title().get_text() == 'Half'
    with pytest.raises(ValueError, match="'Index' cannot be used"):
        quail.plot(fegg, listname='Index', ax=plt.figure().gca())
    with pytest.raises(ValueError, match="'Value' cannot be used"):
        quail.plot(results['scalar_halves'], subjname='Value',
                   ax=plt.figure().gca())
    # 'Index' is free when there is one value per list
    ax = quail.plot(results['scalar_halves'], listname='Index',
                    ax=plt.figure().gca())
    assert ax.get_xlabel() == 'Index'


def test_xlabel_applies_to_any_analysis(results):
    ax = quail.plot(results['spc'], xlabel='Serial position')
    assert ax.get_xlabel() == 'Serial position'
    axes = quail.plot([results['spc'], results['sequence_halves']],
                      xlabel=['Serial position', None])
    assert [a.get_xlabel() for a in axes] == ['Serial position', 'Index']


# 3. precision and distinctiveness -------------------------------------------

@pytest.mark.parametrize('analysis, label', [
    ('precision', 'Precision'), ('distinctiveness', 'Distinctiveness')])
def test_single_feature_gives_one_violin_or_bar_without_tick_label(
        results, analysis, label):
    fegg = results[analysis]
    assert list(fegg.data.columns) == ['topics']
    ax = quail.plot(fegg)                      # violin by default
    assert ax.get_ylabel() == label
    assert ax.get_xlabel() == ''
    assert tick_labels(ax) == []
    assert ax.get_legend() is None
    assert len(ax.patches) == 0 and len(ax.collections) >= 1

    ax = quail.plot(fegg, plot_style='bar', ax=plt.figure().gca())
    assert tick_labels(ax) == [] and ax.get_ylabel() == label
    heights = [bar.get_height() for bar in ax.patches]
    np.testing.assert_allclose(heights, [fegg.data['topics'].mean()])
    low, high = ax.get_ylim()
    assert low <= 0 and high >= fegg.data['topics'].mean()

    ax = quail.plot(fegg, plot_style='swarm', ax=plt.figure().gca())
    assert sum(len(c.get_offsets()) for c in ax.collections) == len(fegg.data)
    np.testing.assert_allclose(
        sorted(np.concatenate([c.get_offsets()[:, 1] for c in ax.collections])),
        sorted(fegg.data['topics'].values))

    ax = quail.plot(fegg, plot_style='kde', ax=plt.figure().gca())
    assert ax.get_xlabel() == label and ax.get_ylabel() == 'Density'
    assert len(drawn_lines(ax)) == 1


def test_distinctiveness_axis_is_not_limited_to_0_1(results):
    fegg = results['distinctiveness']
    assert fegg.data['topics'].min() > 1          # z-scores, not proportions
    for style in ['violin', 'bar', 'swarm']:
        ax = quail.plot(fegg, plot_style=style, ax=plt.figure().gca())
        low, high = ax.get_ylim()
        assert high >= fegg.data['topics'].max() if style != 'bar' else \
            high >= fegg.data['topics'].mean()
    ax = quail.plot(fegg, ylim=[2, 5], ax=plt.figure().gca())
    assert tuple(ax.get_ylim()) == (2, 5)


@pytest.mark.parametrize('analysis, label', [
    ('precision2', 'Precision'), ('distinctiveness2', 'Distinctiveness')])
def test_several_features_are_on_the_x_axis(results, analysis, label):
    fegg = results[analysis]
    assert list(fegg.data.columns) == ['topics', 'temporal']
    ax = quail.plot(fegg, plot_style='bar')
    assert ax.get_xlabel() == 'Feature' and ax.get_ylabel() == label
    assert tick_labels(ax) == ['topics', 'temporal']
    heights = bar_heights(ax)
    assert heights.shape == (1, 2)
    np.testing.assert_allclose(heights[0], fegg.data.mean().values)
    assert ax.get_legend() is None

    ax = quail.plot(fegg, ax=plt.figure().gca())           # violins
    assert tick_labels(ax) == ['topics', 'temporal']
    assert len(ax.patches) == 0 and len(ax.collections) >= 1

    groups = ['a'] * 8 + ['b'] * 9
    ax = quail.plot(fegg, plot_style='bar', plot_type='subject',
                    subjgroup=groups, ax=plt.figure().gca())
    assert legend_labels(ax) == ['a', 'b']
    heights = bar_heights(ax)
    np.testing.assert_allclose(heights[0], fegg.data.iloc[:8].mean().values)
    np.testing.assert_allclose(heights[1], fegg.data.iloc[8:].mean().values)

    with pytest.raises(ValueError, match="plot_type 'split' is not valid for"):
        quail.plot(fegg, plot_type='split')


def test_several_features_kde(results):
    fegg = results['distinctiveness2']
    ax = quail.plot(fegg, plot_style='kde')
    assert ax.get_xlabel() == 'Distinctiveness'
    assert len(drawn_lines(ax)) == 2
    assert legend_labels(ax) == ['topics', 'temporal']
    assert ax.get_legend().get_title().get_text() == 'Feature'


def test_single_feature_with_subject_groups_keeps_its_ticks(results):
    fegg = results['precision']
    groups = ['a'] * 8 + ['b'] * 9
    ax = quail.plot(fegg, plot_style='bar', plot_type='subject',
                    subjgroup=groups)
    assert tick_labels(ax) == ['a', 'b']
    assert ax.get_xlabel() == 'Subject Group'
    np.testing.assert_allclose(
        [bar.get_height() for bar in ax.patches],
        [fegg.data.iloc[:8].values.mean(), fegg.data.iloc[8:].values.mean()])


# 4. list groups given to quail.plot -----------------------------------------

def test_listgroup_at_plot_time_matches_analyze_for_fingerprints(results):
    per_list, grouped = results['fingerprint'], results['fingerprint_halves']
    assert per_list.data.shape[0] == N_SUBJECTS * 8
    ax1 = quail.plot(per_list, listgroup=HALVES, plot_style='bar')
    ax2 = quail.plot(grouped, plot_style='bar', ax=plt.figure().gca())
    assert tick_labels(ax1) == tick_labels(ax2) == list(grouped.data.columns)
    assert legend_labels(ax1) == legend_labels(ax2) == ['early', 'late']
    h1, h2 = bar_heights(ax1), bar_heights(ax2)
    assert h1.shape == (2, grouped.data.shape[1])
    np.testing.assert_allclose(h1, h2)
    np.testing.assert_allclose(h1[0], group_means(grouped, 'early'))
    np.testing.assert_allclose(h1[1], group_means(grouped, 'late'))
    # the results themselves are not changed
    assert per_list.data.shape[0] == N_SUBJECTS * 8


def test_listgroup_at_plot_time_for_posgroup_accuracy(results):
    grouped = results['posgroup_halves']
    ax = quail.plot(results['posgroup'], listgroup=HALVES)
    assert tick_labels(ax) == GROUPS
    assert legend_labels(ax) == ['early', 'late']
    heights = bar_heights(ax)
    np.testing.assert_allclose(heights[0], group_means(grouped, 'early'))
    np.testing.assert_allclose(heights[1], group_means(grouped, 'late'))


def test_listgroup_at_plot_time_for_custom_analyses(results):
    grouped = results['scalar_halves']
    ax = quail.plot(results['scalar'], listgroup=HALVES)
    assert tick_labels(ax) == ['early', 'late']
    heights = [bar.get_height() for bar in ax.patches if bar.get_height() > 0]
    np.testing.assert_allclose(sorted(heights), sorted(
        [group_means(grouped, 'early')[0], group_means(grouped, 'late')[0]]))

    grouped = results['sequence_halves']
    ax = quail.plot(results['sequence'], listgroup=HALVES, errorbar=None,
                    ax=plt.figure().gca())
    lines = drawn_lines(ax)
    assert len(lines) == 2
    np.testing.assert_allclose(lines[0].get_ydata(), group_means(grouped, 'early'))
    np.testing.assert_allclose(lines[1].get_ydata(), group_means(grouped, 'late'))


def test_listgroup_at_plot_time_for_precision(egg, results):
    # the automatic data have two vector features (colour and location)
    per_list = egg.analyze('precision', distance='euclidean')
    grouped = egg.analyze('precision', distance='euclidean', listgroup=HALVES)
    assert list(per_list.data.columns) == ['color', 'location']
    ax = quail.plot(per_list, listgroup=HALVES, plot_style='bar')
    assert tick_labels(ax) == ['color', 'location']
    assert legend_labels(ax) == ['early', 'late']
    heights = bar_heights(ax)
    np.testing.assert_allclose(heights[0], group_means(grouped, 'early'))
    np.testing.assert_allclose(heights[1], group_means(grouped, 'late'))

    # one list per subject in the naturalistic data: one label
    fegg = results['distinctiveness2']
    ax = quail.plot(fegg, listgroup=['recall'], plot_style='bar', legend=True,
                    ax=plt.figure().gca())
    assert legend_labels(ax) == ['recall']
    np.testing.assert_allclose(bar_heights(ax)[0], fegg.data.mean().values)


@pytest.mark.parametrize('name', ['posgroup_halves', 'scalar_halves',
                                  'sequence_halves', 'fingerprint_halves'])
def test_listgroup_that_cannot_be_applied_is_a_clear_error(results, name):
    # results that are already grouped cannot be grouped again by list
    with pytest.raises(ValueError, match='pass listgroup to analyze'):
        quail.plot(results[name], listgroup=['x'] * 4 + ['y'] * 4)
    with pytest.raises(ValueError, match=r"listgroup has 3 label\(s\)"):
        quail.plot(results[name], listgroup=['a', 'b', 'c'])
    # already grouped by exactly these labels: nothing to do
    ax = quail.plot(results[name], listgroup=['early', 'late'])
    assert ax is not None


# 5. the general machinery ---------------------------------------------------

@pytest.mark.parametrize('name', ['posgroup_halves', 'scalar_halves',
                                  'sequence_halves', 'precision',
                                  'distinctiveness', 'distinctiveness2'])
def test_ax_title_ylim_legend_and_save_path(results, name, tmp_path):
    fig, ax = plt.subplots()
    path = tmp_path / (name + '.png')
    out = quail.plot(results[name], ax=ax, title='A title', ylim=[-1, 20],
                     legend=False, save_path=str(path))
    assert out is ax
    assert ax.get_title() == 'A title'
    assert tuple(ax.get_ylim()) == (-1, 20)
    assert ax.get_legend() is None
    assert path.exists() and path.stat().st_size > 1000
    assert plt.get_fignums() == [fig.number]


def test_legend_true_is_drawn_for_a_single_group(results):
    ax = quail.plot(results['distinctiveness2'], plot_style='bar', legend=True)
    assert ax.get_legend() is not None


def test_mixed_list_of_results(results, tmp_path):
    feggs = [results['posgroup_halves'], results['scalar_halves'],
             results['sequence_halves'], results['precision'],
             results['distinctiveness2'], results['spc']]
    path = tmp_path / 'mixed.png'
    axes = quail.plot(feggs, title=['a', 'b', 'c', 'd', 'e', 'f'],
                      save_path=str(path))
    assert axes.shape == (6,)
    assert len(set(a.figure for a in axes)) == 1
    assert [a.get_title() for a in axes] == ['a', 'b', 'c', 'd', 'e', 'f']
    assert [a.get_ylabel() for a in axes] == [
        'Accuracy', 'n_recalled', 'recall_by_quarter', 'Precision',
        'Distinctiveness', 'Proportion recalled']
    assert [a.get_xlabel() for a in axes] == [
        'Position group', 'List', 'Index', '', 'Feature', 'Position']
    assert tick_labels(axes[0]) == GROUPS
    assert tick_labels(axes[4]) == ['topics', 'temporal']
    # feature names are slanted in the narrow panels of a list
    assert all(t.get_rotation() == 30 for t in axes[4].get_xticklabels())
    assert all(t.get_rotation() == 0 for t in axes[0].get_xticklabels())
    assert len(drawn_lines(axes[2])) == 2
    assert path.exists() and path.stat().st_size > 1000


def test_nested_list_with_a_style_per_panel(results):
    feggs = [[results['posgroup_halves'], results['sequence_halves'],
              results['precision']],
             [results['distinctiveness'], results['distinctiveness2'],
              results['scalar_halves']]]
    styles = [['violin', None, 'kde'], ['bar', 'swarm', 'kde']]
    axes = quail.plot(feggs, plot_style=styles)
    assert axes.shape == (2, 3)
    assert axes[0, 2].get_xlabel() == 'Precision'
    assert axes[1, 2].get_xlabel() == 'n_recalled'
    assert tick_labels(axes[1, 1]) == ['topics', 'temporal']
    np.testing.assert_allclose(
        [b.get_height() for b in axes[1, 0].patches],
        [results['distinctiveness'].data['topics'].mean()])
    # a style for a panel that is always drawn as lines is an error, and the
    # figure that was started is closed
    with pytest.raises(ValueError, match='always drawn as lines'):
        quail.plot(feggs, plot_style='bar')
    assert len(plt.get_fignums()) == 1


def test_grid_of_posgroup_accuracy(results, tmp_path):
    fegg = results['posgroup_halves']
    path = tmp_path / 'grid.png'
    panels = quail.plot(fegg, plot_type='grid', ncols=4, title='Everyone',
                        save_path=str(path))
    assert len(panels) == N_SUBJECTS
    assert [p.get_title() for p in panels] == [str(s) for s in range(N_SUBJECTS)]
    fig = panels[0].figure
    assert fig.get_supxlabel() == 'Position group'
    assert fig.get_supylabel() == 'Accuracy'
    assert fig.get_suptitle() == 'Everyone'
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ['early', 'late']
    for subject, panel in enumerate(panels):
        heights = bar_heights(panel)
        np.testing.assert_allclose(heights[0], fegg.data.loc[(subject, 'early')].values)
        np.testing.assert_allclose(heights[1], fegg.data.loc[(subject, 'late')].values)
    assert tick_labels(panels[-1]) == GROUPS
    assert path.exists()


def test_grid_of_custom_and_naturalistic_results(results):
    panels = quail.plot(results['sequence_halves'], plot_type='grid')
    assert len(panels) == N_SUBJECTS
    fig = panels[0].figure
    assert fig.get_supxlabel() == 'Index'
    assert fig.get_supylabel() == 'recall_by_quarter'
    for subject, panel in enumerate(panels):
        lines = drawn_lines(panel)
        assert len(lines) == 2
        np.testing.assert_allclose(
            lines[0].get_ydata(),
            results['sequence_halves'].data.loc[(subject, 'early')].values)
    plt.close('all')

    panels = quail.plot(results['scalar_halves'], plot_type='grid', ncols=3)
    assert panels[0].figure.get_supylabel() == 'n_recalled'
    heights = [b.get_height() for b in panels[2].patches if b.get_height() > 0]
    np.testing.assert_allclose(
        sorted(heights),
        sorted(results['scalar_halves'].data.loc[2].values.ravel()))
    plt.close('all')

    # features: bars by default in a grid (one score per subject and feature)
    fegg = results['distinctiveness2']
    panels = quail.plot(fegg, plot_type='grid', subjconds=[0, 1, 2, 3])
    assert len(panels) == 4
    assert panels[0].figure.get_supylabel() == 'Distinctiveness'
    assert panels[0].figure.get_supxlabel() == 'Feature'
    for subject, panel in enumerate(panels):
        np.testing.assert_allclose(bar_heights(panel)[0],
                                   fegg.data.loc[subject].values.ravel())
    assert tick_labels(panels[-1]) == ['topics', 'temporal']
    plt.close('all')

    panels = quail.plot(results['precision'], plot_type='grid',
                        subjconds=[0, 1, 2])
    assert len(panels) == 3
    for subject, panel in enumerate(panels):
        np.testing.assert_allclose(
            [b.get_height() for b in panel.patches],
            results['precision'].data.loc[subject].values.ravel())


def test_grid_kde_and_grid_errors(results):
    # per-list accuracy by position group: one curve per group in each panel
    panels = quail.plot(results['posgroup'], plot_type='grid', plot_style='kde',
                        subjconds=[0, 1, 2])
    assert len(panels) == 3
    for panel in panels:
        assert len(drawn_lines(panel)) == 3
    assert [t.get_text() for t in panels[0].figure.legends[0].get_texts()] == GROUPS
    plt.close('all')
    with pytest.raises(ValueError, match='not valid for custom'):
        quail.plot(results['sequence_halves'], plot_type='grid',
                   plot_style='kde')
    with pytest.raises(ValueError, match='ax cannot be given'):
        quail.plot(results['posgroup_halves'], plot_type='grid',
                   ax=plt.figure().gca())


def test_friedegg_plot_method_and_global_state(results):
    before = dict(matplotlib.rcParams)
    ax = results['posgroup_halves'].plot()
    assert tick_labels(ax) == GROUPS
    ax = results['sequence_halves'].plot(ax=plt.figure().gca())
    assert ax.get_ylabel() == 'recall_by_quarter'
    assert dict(matplotlib.rcParams) == before
