"""
Plots of the response-time analyses ('irt' and 'lagcrl'), whole-number ticks
for positions, lags and output transitions, and list groups given to
quail.plot.

None of the example datasets has recall times, so the eggs used here are the
first subjects of the 'automatic' example data with made-up but plausible
times: the gap between two responses grows with output position (0.9 s plus
a gamma-distributed amount), and each response lasts 0.3 to 0.8 s.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import seaborn as sns

import quail

N_SUBJECTS = 6
N_LISTS = 8
HALVES = ['early'] * 4 + ['late'] * 4
IRT_LABEL = 'Inter-response time (s)'


def timed_egg():
    base = quail.load_example_data('automatic').crack(
        subjects=list(range(N_SUBJECTS)))
    pres_items, rec_items = base.get_pres_items(), base.get_rec_items()
    rng = np.random.default_rng(0)
    pres, rec, onsets, offsets = [], [], [], []
    for subject in range(N_SUBJECTS):
        sub = [[], [], [], []]
        for (_, shown), (_, said) in zip(pres_items.loc[subject].iterrows(),
                                         rec_items.loc[subject].iterrows()):
            words = [w for w in said.values if isinstance(w, str)]
            output_position = np.arange(len(words))
            gaps = 0.9 + rng.gamma(4.0, (0.25 + 0.12 * output_position) / 4.0)
            starts = np.cumsum(gaps)
            ends = starts + rng.uniform(0.3, 0.8, len(words))
            sub[0].append([w for w in shown.values if isinstance(w, str)])
            sub[1].append(words)
            sub[2].append(starts.tolist())
            sub[3].append(ends.tolist())
        pres.append(sub[0])
        rec.append(sub[1])
        onsets.append(sub[2])
        offsets.append(sub[3])
    return quail.Egg(pres=pres, rec=rec, rec_onsets=onsets,
                     rec_offsets=offsets)


@pytest.fixture(scope='module')
def egg():
    return timed_egg()


@pytest.fixture(scope='module')
def grouped(egg):
    """Analyses with the lists in two groups (one row per subject and group)."""
    return {a: egg.analyze(a, listgroup=HALVES)
            for a in ['irt', 'lagcrl', 'spc', 'pfr', 'lagcrp', 'accuracy']}


@pytest.fixture(scope='module')
def ungrouped(egg):
    """Analyses with one row per subject and list."""
    return {a: egg.analyze(a)
            for a in ['irt', 'lagcrl', 'spc', 'lagcrp', 'accuracy']}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def drawn_lines(ax):
    return [l for l in ax.get_lines() if len(l.get_xdata()) > 0]


def group_curve(fegg, group, level=1):
    """x and y of the mean over the rows of one group, where there is data."""
    mean = fegg.data.xs(group, level=level).mean()
    known = mean.notna().values
    return np.asarray(fegg.data.columns)[known].astype(float), mean.values[known]


def lag_columns(fegg):
    """The lag of every column of a lagcrp/lagcrl FriedEgg."""
    half = fegg.data.shape[1] // 2
    return np.arange(-half, half + 1)


def has_line(ax, x, y):
    return any(len(l.get_xdata()) == len(x) and
               np.allclose(l.get_xdata(), x) and np.allclose(l.get_ydata(), y)
               for l in drawn_lines(ax))


def assert_integer_ticks(ax):
    ax.figure.canvas.draw()
    low, high = sorted(ax.get_xlim())
    ticks = np.array([t for t in ax.get_xticks() if low <= t <= high])
    assert len(ticks) >= 2
    assert np.allclose(ticks, np.round(ticks)), ticks


def test_the_egg_has_times_that_grow_with_output_position(egg, grouped):
    assert egg.rec_onsets is not None and egg.rec_offsets is not None
    data = grouped['irt'].data
    assert np.nanmin(data.values) > 0.9
    assert data[8].mean() > data[1].mean() + 0.3


# 1. irt -----------------------------------------------------------------------

def test_irt_plot_shows_the_mean_time_per_output_transition(grouped):
    fegg = grouped['irt']
    fig, ax = plt.subplots()
    returned = quail.plot(fegg, ax=ax)
    assert returned is ax
    assert ax.get_ylabel() == IRT_LABEL
    assert ax.get_xlabel() == 'Output transition'

    lines = drawn_lines(ax)
    assert len(lines) == 2
    furthest = 0
    for group in ['early', 'late']:
        x, y = group_curve(fegg, group)
        assert x[0] == 1 and len(x) > 8
        assert has_line(ax, x, y)
        furthest = max(furthest, x.max())
    # error bands, as for the serial position curve
    assert len(ax.collections) == 2

    # the y axis starts at 0 and is not cut off at 1 (times are in seconds)
    bottom, top = ax.get_ylim()
    assert bottom == 0
    highest = max(l.get_ydata().max() for l in lines)
    assert highest > 2 and top >= highest
    # the x axis spans the transitions that have data
    assert ax.get_xlim() == (1, furthest)
    assert_integer_ticks(ax)
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == [
        'early', 'late']
    assert ax.get_legend().get_title().get_text() == 'List'


def test_irt_plot_by_subject_group(grouped):
    fegg = grouped['irt']
    subjgroup = ['young'] * 3 + ['old'] * 3
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, subjgroup=subjgroup, plot_type='subject',
               subjname='Age')
    assert len(drawn_lines(ax)) == 2
    assert ax.get_legend().get_title().get_text() == 'Age'
    for subjects in [[0, 1, 2], [3, 4, 5]]:
        mean = fegg.data.loc[subjects].mean()
        known = mean.notna().values
        assert has_line(ax, np.asarray(fegg.data.columns)[known],
                        mean.values[known])


def test_irt_single_group_has_one_line_and_no_legend(egg):
    fegg = egg.analyze('irt', listgroup=['all'] * N_LISTS)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax)
    assert len(drawn_lines(ax)) == 1
    assert ax.get_legend() is None
    assert has_line(ax, *group_curve(fegg, 'all'))


def test_irt_from_offset_plots_the_shorter_silent_gaps(egg):
    onset = egg.analyze('irt', listgroup=['all'] * N_LISTS)
    offset = egg.analyze('irt', listgroup=['all'] * N_LISTS, irt_from='offset')
    axes = quail.plot([onset, offset])
    first, second = [drawn_lines(ax)[0].get_ydata() for ax in axes]
    assert np.all(second < first)
    assert has_line(axes[1], *group_curve(offset, 'all'))


def test_results_without_columns_cannot_be_plotted():
    egg = quail.Egg(pres=[[['a', 'b']]], rec=[[['a']]], rec_onsets=[[[1.0]]])
    fegg = egg.analyze('irt')
    assert fegg.data.shape[1] == 0
    with pytest.raises(ValueError, match='nothing to plot'):
        quail.plot(fegg)


# 2. lagcrl --------------------------------------------------------------------

def test_lagcrl_plot_is_drawn_like_the_lagcrp(grouped):
    fegg = grouped['lagcrl']
    lags = lag_columns(fegg)
    fig, ax = plt.subplots()
    returned = quail.plot(fegg, ax=ax)
    assert returned is ax
    assert ax.get_ylabel() == IRT_LABEL
    assert ax.get_xlabel() == 'Lag'

    crp = quail.plot(grouped['lagcrp'], ax=plt.subplots()[1])
    assert crp.get_xlabel() == ax.get_xlabel()

    # two segments per group, and none of them crosses lag 0
    lines = drawn_lines(ax)
    assert len(lines) == 4
    for line in lines:
        x = line.get_xdata()
        assert np.all(x < 0) or np.all(x > 0)
    assert sum(np.all(l.get_xdata() < 0) for l in lines) == 2

    largest = 0
    for group in ['early', 'late']:
        mean = fegg.data.xs(group, level=1).mean().values
        assert np.isnan(mean[lags == 0]).all()
        for side in [lags < 0, lags > 0]:
            known = side & ~np.isnan(mean)
            assert known.sum() > 3
            assert has_line(ax, lags[known], mean[known])
            largest = max(largest, np.abs(lags[known]).max())

    # the lags that have data, symmetric about 0
    assert ax.get_xlim() == (-largest, largest)
    assert_integer_ticks(ax)
    # times in seconds: the axis is not limited to 0-1
    highest = max(l.get_ydata().max() for l in lines)
    assert highest > 1.5 and ax.get_ylim()[1] >= highest
    # one legend entry per group (not one per segment)
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == [
        'early', 'late']


def test_lagcrl_legend_rules_are_those_of_the_lagcrp(egg, grouped):
    fig, ax = plt.subplots()
    quail.plot(grouped['lagcrl'], ax=ax, legend=False)
    assert ax.get_legend() is None

    one = egg.analyze('lagcrl', listgroup=['all'] * N_LISTS)
    fig, ax = plt.subplots()
    quail.plot(one, ax=ax)
    assert ax.get_legend() is None
    assert len(drawn_lines(ax)) == 2

    fig, ax = plt.subplots()
    quail.plot(one, ax=ax, legend=True)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['all']


def test_lagcrl_with_ts_spans_the_lags_analysed(egg):
    fegg = egg.analyze('lagcrl', listgroup=HALVES, ts=3)
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax)
    assert ax.get_xlim() == (-3, 3)
    assert_integer_ticks(ax)


def test_lagcrl_by_subject_group(grouped):
    fig, ax = plt.subplots()
    quail.plot(grouped['lagcrl'], ax=ax, plot_type='subject',
               subjgroup=['a', 'a', 'a', 'b', 'b', 'b'])
    assert len(drawn_lines(ax)) == 4
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == [
        'a', 'b']


# 3. the existing mechanisms ---------------------------------------------------

@pytest.mark.parametrize('analysis', ['irt', 'lagcrl'])
def test_title_limits_and_save_path(grouped, analysis, tmp_path):
    path = tmp_path / (analysis + '.png')
    fig, ax = plt.subplots()
    quail.plot(grouped[analysis], ax=ax, title='Timing', xlim=[-4, 9],
               ylim=[0.5, 7], save_path=str(path))
    assert ax.get_title() == 'Timing'
    assert ax.get_xlim() == (-4, 9)
    assert ax.get_ylim() == (0.5, 7)
    assert path.stat().st_size > 5000
    assert plt.imread(str(path)).shape[2] in (3, 4)


@pytest.mark.parametrize('analysis, per_group', [('irt', 1), ('lagcrl', 2)])
def test_conditions_select_what_is_drawn(grouped, analysis, per_group):
    fegg = grouped[analysis]
    before = fegg.data.copy()
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, listconds=['late'])
    assert len(drawn_lines(ax)) == per_group
    if analysis == 'irt':
        assert has_line(ax, *group_curve(fegg, 'late'))

    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, subjconds=[1, 4])
    assert len(drawn_lines(ax)) == 2 * per_group
    if analysis == 'irt':
        mean = fegg.data.loc[[1, 4]].xs('early', level=1).mean()
        known = mean.notna().values
        assert has_line(ax, np.asarray(fegg.data.columns)[known],
                        mean.values[known])
    assert fegg.data.equals(before)


@pytest.mark.parametrize('analysis', ['irt', 'lagcrl'])
@pytest.mark.parametrize('plot_style', ['kde', 'bar', 'violin', 'swarm'])
def test_styles_for_scores_are_rejected(grouped, analysis, plot_style):
    with pytest.raises(ValueError) as error:
        quail.plot(grouped[analysis], plot_style=plot_style)
    assert "plot_style '" + plot_style + "' is not valid for " + analysis in str(error.value)
    assert plt.get_fignums() == []
    with pytest.raises(ValueError):
        quail.plot(grouped[analysis], plot_type='grid', plot_style=plot_style)
    assert plt.get_fignums() == []


@pytest.mark.parametrize('analysis', ['irt', 'lagcrl'])
def test_split_and_unknown_types_and_keywords_are_rejected(grouped, analysis):
    with pytest.raises(ValueError, match="plot_type 'split' is not valid"):
        quail.plot(grouped[analysis], plot_type='split')
    with pytest.raises(ValueError, match="plot_style 'pie' is not valid"):
        quail.plot(grouped[analysis], plot_style='pie')
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        quail.plot(grouped[analysis], nope=1)


def test_seaborn_keywords_reach_the_lines(grouped):
    fig, ax = plt.subplots()
    quail.plot(grouped['irt'], ax=ax, palette=['red', 'blue'], linewidth=3,
               errorbar=None)
    lines = drawn_lines(ax)
    assert [matplotlib.colors.to_rgb(l.get_color()) for l in lines] == [
        (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    assert all(l.get_linewidth() == 3 for l in lines)
    assert len(ax.collections) == 0


def test_list_of_results_mixed_with_other_analyses(grouped, tmp_path):
    path = tmp_path / 'row.png'
    results = [grouped['spc'], grouped['lagcrp'], grouped['irt'],
               grouped['lagcrl']]
    axes = quail.plot(results, title=['a', 'b', 'c', 'd'],
                      save_path=str(path))
    assert axes.shape == (4,)
    assert [ax.get_ylabel() for ax in axes] == [
        'Proportion recalled', 'Conditional response probability', IRT_LABEL,
        IRT_LABEL]
    assert [ax.get_xlabel() for ax in axes] == [
        'Position', 'Lag', 'Output transition', 'Lag']
    assert [ax.get_title() for ax in axes] == ['a', 'b', 'c', 'd']
    assert [len(drawn_lines(ax)) for ax in axes] == [2, 4, 2, 4]
    assert has_line(axes[2], *group_curve(grouped['irt'], 'early'))
    assert axes[2].get_ylim()[0] == 0
    for ax in axes:
        assert_integer_ticks(ax)
    assert path.stat().st_size > 5000

    # a style for the scores is given per panel
    axes = quail.plot([grouped['accuracy'], grouped['irt']],
                      plot_style=['violin', None])
    assert axes[1].get_ylabel() == IRT_LABEL
    plt.close('all')
    with pytest.raises(ValueError, match="not valid for irt"):
        quail.plot([grouped['accuracy'], grouped['irt']], plot_style='violin')
    assert plt.get_fignums() == []


def test_nested_list_with_per_panel_limits(grouped):
    results = [[grouped['irt'], grouped['lagcrl']],
               [grouped['lagcrl'], grouped['accuracy']]]
    axes = quail.plot(results, ylim=[[[0, 9], None], [None, [0, 1]]])
    assert axes.shape == (2, 2)
    assert axes[0, 0].get_ylim() == (0, 9)
    assert axes[1, 1].get_ylim() == (0, 1)
    assert axes[0, 1].get_ylabel() == axes[1, 0].get_ylabel() == IRT_LABEL
    assert axes[0, 1].get_ylim() == axes[1, 0].get_ylim()
    assert axes[1, 1].get_ylabel() == 'Accuracy'


@pytest.mark.parametrize('analysis, per_group', [('irt', 1), ('lagcrl', 2)])
def test_grid_draws_each_subjects_curves(grouped, analysis, per_group,
                                         tmp_path):
    fegg = grouped[analysis]
    path = tmp_path / 'grid.png'
    axes = quail.plot(fegg, plot_type='grid', ncols=3, title='Every subject',
                      save_path=str(path))
    assert axes.shape == (N_SUBJECTS,)
    fig = axes[0].figure
    assert [ax.get_title() for ax in axes] == [str(s) for s in range(N_SUBJECTS)]
    assert fig.get_supylabel() == IRT_LABEL
    assert fig.get_supxlabel() == ('Output transition' if analysis == 'irt'
                                   else 'Lag')
    assert fig.get_suptitle() == 'Every subject'
    assert len(fig.legends) == 1
    assert path.stat().st_size > 5000

    columns = (np.asarray(fegg.data.columns, dtype=float) if analysis == 'irt'
               else lag_columns(fegg).astype(float))
    furthest, highest = 0, 0
    for subject, ax in zip(range(N_SUBJECTS), axes):
        assert len(drawn_lines(ax)) == 2 * per_group
        for group in ['early', 'late']:
            row = fegg.data.loc[(subject, group)].values.astype(float)
            sides = ([columns > 0] if analysis == 'irt'
                     else [columns < 0, columns > 0])
            for side in sides:
                known = side & ~np.isnan(row)
                assert has_line(ax, columns[known], row[known])
                furthest = max(furthest, np.abs(columns[known]).max())
                highest = max(highest, row[known].max())
        assert_integer_ticks(ax)

    # the shared axes show the data of every panel
    low = 1 if analysis == 'irt' else -furthest
    assert all(ax.get_xlim() == (low, furthest) for ax in axes)
    assert all(ax.get_ylim()[1] >= highest for ax in axes)
    if analysis == 'irt':
        assert all(ax.get_ylim()[0] == 0 for ax in axes)


def test_grid_limits_can_be_set(grouped):
    axes = quail.plot(grouped['irt'], plot_type='grid', xlim=[1, 5],
                      ylim=[1, 3])
    assert all(ax.get_xlim() == (1, 5) and ax.get_ylim() == (1, 3)
               for ax in axes)


# 4. whole-number ticks ----------------------------------------------------------

@pytest.mark.parametrize('analysis', ['spc', 'pfr', 'pnr', 'lagcrp', 'irt',
                                      'lagcrl'])
def test_positions_lags_and_transitions_have_integer_ticks(egg, analysis):
    kwargs = {'position': 1} if analysis == 'pnr' else {}
    fegg = egg.analyze(analysis, listgroup=HALVES, **kwargs)

    # single plots, large and small
    for figsize in [(6.4, 4.8), (2.5, 2), (11, 3)]:
        fig, ax = plt.subplots(figsize=figsize)
        quail.plot(fegg, ax=ax)
        assert_integer_ticks(ax)
        plt.close(fig)

    # zoomed in to a few positions, where matplotlib would use 2.5 or 0.5
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, xlim=[1, 4])
    assert_integer_ticks(ax)

    for ax in quail.plot([fegg, fegg, fegg]):
        assert_integer_ticks(ax)
    for ax in quail.plot([[fegg, fegg], [fegg, fegg]], figsize=(5, 4)).ravel():
        assert_integer_ticks(ax)
    for ncols in [None, 2]:
        for ax in quail.plot(fegg, plot_type='grid', ncols=ncols):
            assert_integer_ticks(ax)
        plt.close('all')


# 5. listgroup and subjgroup given to plot -------------------------------------

@pytest.mark.parametrize('analysis', ['irt', 'lagcrl', 'spc', 'lagcrp',
                                      'accuracy'])
def test_listgroup_groups_the_lists_like_analyze_does(grouped, ungrouped,
                                                      analysis):
    fegg = ungrouped[analysis]
    before = fegg.data.copy()
    assert fegg.data.shape[0] == N_SUBJECTS * N_LISTS

    fig, (ax1, ax2) = plt.subplots(1, 2)
    quail.plot(fegg, ax=ax1, listgroup=HALVES)
    quail.plot(grouped[analysis], ax=ax2)
    assert fegg.data.equals(before)

    if analysis == 'accuracy':
        heights = [[p.get_height() for p in ax.patches if p.get_height() > 0]
                   for ax in (ax1, ax2)]
        assert len(heights[0]) == 2
        assert np.allclose(heights[0], heights[1])
        assert [t.get_text() for t in ax1.get_xticklabels()] == ['early', 'late']
        return
    first, second = drawn_lines(ax1), drawn_lines(ax2)
    assert len(first) == len(second) == (4 if 'lag' in analysis else 2)
    for line in second:
        assert has_line(ax1, line.get_xdata(), line.get_ydata())
    assert sorted(t.get_text() for t in ax1.get_legend().get_texts()) == [
        'early', 'late']
    # without it, every list is a group of its own
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax)
    assert len(drawn_lines(ax)) == N_LISTS * len(first) // 2


def test_listgroup_per_subject_and_with_conditions(ungrouped):
    fegg = ungrouped['irt']
    odd_even = ['odd', 'even'] * 4
    nested = [HALVES] * 3 + [odd_even] * 3
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, listgroup=nested, listconds=['early'],
               errorbar=None)
    lines = drawn_lines(ax)
    assert len(lines) == 1
    # only the first three subjects have 'early' lists: their lists 0-3
    per_subject = [fegg.data.loc[s].iloc[:4].mean() for s in [0, 1, 2]]
    mean = pd.concat(per_subject, axis=1).mean(axis=1).values
    known = ~np.isnan(mean)
    assert has_line(ax, np.asarray(fegg.data.columns)[known], mean[known])


def test_listgroup_in_a_grid_and_in_a_list(ungrouped, grouped):
    axes = quail.plot(ungrouped['irt'], plot_type='grid', listgroup=HALVES)
    expected = quail.plot(grouped['irt'], plot_type='grid')
    for ax, other in zip(axes, expected):
        assert len(drawn_lines(ax)) == 2
        for line in drawn_lines(other):
            assert has_line(ax, line.get_xdata(), line.get_ydata())
    plt.close('all')

    # a flat list of labels is one listgroup, used for every panel
    axes = quail.plot([ungrouped['spc'], ungrouped['irt']], listgroup=HALVES)
    assert [len(drawn_lines(ax)) for ax in axes] == [2, 2]


def test_listgroup_of_the_wrong_length_is_an_error(ungrouped, grouped):
    with pytest.raises(ValueError, match=r"listgroup has 3 label\(s\) and "
                                         r"subject 0 has 8 row\(s\)"):
        quail.plot(ungrouped['irt'], listgroup=['a', 'b', 'c'])
    with pytest.raises(ValueError, match="pass listgroup to analyze"):
        quail.plot(grouped['irt'], listgroup=['a', 'b', 'c'])
    with pytest.raises(ValueError, match=r"labels for 2 subject\(s\)"):
        quail.plot(ungrouped['irt'], listgroup=[HALVES, HALVES])


def test_listgroup_already_used_in_analyze_changes_nothing(grouped):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    quail.plot(grouped['irt'], ax=ax1, listgroup=HALVES)
    quail.plot(grouped['irt'], ax=ax2)
    assert len(drawn_lines(ax1)) == 2
    for line in drawn_lines(ax2):
        assert has_line(ax1, line.get_xdata(), line.get_ydata())


def test_subjgroup_labels_the_subjects(grouped):
    fegg = grouped['spc']
    fig, ax = plt.subplots()
    quail.plot(fegg, ax=ax, subjgroup=['x', 'x', 'y', 'y', 'y', 'y'],
               plot_type='subject')
    assert len(drawn_lines(ax)) == 2
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ['x', 'y']
    for subjects in [[0, 1], [2, 3, 4, 5]]:
        mean = fegg.data.loc[subjects].mean()
        assert has_line(ax, np.asarray(fegg.data.columns, dtype=float),
                        mean.values)


# 6. colours and global state --------------------------------------------------

@pytest.mark.parametrize('analysis', ['irt', 'lagcrl'])
def test_default_colours_and_no_change_of_global_state(grouped, analysis):
    viridis = [tuple(np.round(c, 4)) for c in sns.color_palette('viridis', 2)]
    rc_before = dict(matplotlib.rcParams)
    palette_before = sns.color_palette()

    fig, ax = plt.subplots()
    quail.plot(grouped[analysis], ax=ax)
    quail.plot(grouped[analysis], plot_type='grid')
    quail.plot([grouped[analysis], grouped['spc']])

    colors = {tuple(np.round(matplotlib.colors.to_rgb(l.get_color()), 4))
              for l in drawn_lines(ax)}
    assert colors == set(viridis[:2])
    assert sns.color_palette() == palette_before
    assert dict(matplotlib.rcParams) == rc_before


def test_error_bands_are_the_same_on_every_draw(grouped):
    """Bootstrapped error bands use a fixed seed unless seed= is passed"""
    def band(**kwargs):
        ax = quail.plot(grouped['irt'], **kwargs)
        vertices = ax.collections[0].get_paths()[0].vertices.copy()
        plt.close(ax.figure)
        return vertices
    first = band()
    assert all(np.array_equal(first, band()) for _ in range(3))
    assert not np.array_equal(first, band(seed=12345))
