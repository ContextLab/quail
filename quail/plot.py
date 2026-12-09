import contextlib
import math
import re
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
from .helpers import format2tidy, old_temporal_alias
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter

mpl.rcParams['pdf.fonttype'] = 42

# Default font sizes
DEFAULT_LABEL_FONTSIZE = 12

# Default figure sizes in inches, used when neither figsize nor ax is given:
# (width, height) of a single plot, of each panel of a list of results, and
# of each panel of a plot_type='grid' figure (plus a margin for its labels)
DEFAULT_FIGSIZE = (5, 3.5)
DEFAULT_PANEL_SIZE = (3.4, 2.8)
DEFAULT_GRID_PANEL_SIZE = (1.9, 1.6)
DEFAULT_GRID_MARGIN = (0.5, 0.6)

# Colors used when the caller does not pass a palette
DEFAULT_PALETTE = "viridis"

PLOT_STYLES = ['bar', 'violin', 'swarm', 'kde']
PLOT_TYPES = ['list', 'subject', 'split', 'grid']
LINE_PLOT_TYPES = ['list', 'subject', 'grid']

# analyses drawn as lines over positions/lags (the others are drawn with
# plot_style, and also accept plot_type='split')
LINE_ANALYSES = ['spc', 'pfr', 'pnr', 'lagcrp', 'irt', 'lagcrl']

# line analyses that have always ignored plot_style='bar'/'violin'/'swarm';
# the newer ones (irt, lagcrl) raise a ValueError for any plot_style
STYLE_IGNORING_ANALYSES = ['spc', 'pfr', 'pnr', 'lagcrp']

# the value column of the tidy data of the lag-based analyses, and its label
LAG_COLUMNS = {'lagcrp': ('Conditional Response Probability',
                          'Conditional response probability'),
               'lagcrl': ('Inter-response time (s)',
                          'Inter-response time (s)')}

# number of columns of a plot_type='grid' figure unless ncols is given
DEFAULT_GRID_COLUMNS = 5

# quail.plot's own keyword arguments (everything else goes to seaborn)
QUAIL_PLOT_KWARGS = ['subjgroup', 'subjname', 'listgroup', 'listname',
                     'subjconds', 'listconds', 'plot_type', 'plot_style',
                     'title', 'legend', 'xlim', 'ylim', 'save_path', 'show',
                     'ax', 'ncols', 'figsize', 'xlabel']

# keywords whose value for ONE plot can already be a list. For a list of
# FriedEggs these are given one per panel as a list of lists (see plot)
LIST_VALUED_KWARGS = ['subjgroup', 'listgroup', 'subjconds', 'listconds',
                      'xlim', 'ylim', 'palette', 'order', 'hue_order',
                      'color', 'dashes', 'markers', 'sizes', 'size_order',
                      'style_order', 'hue_norm', 'size_norm', 'bw_adjust',
                      'clip', 'gridsize']

# keywords that belong to the whole figure and are never given per panel
FIGURE_KWARGS = ['save_path', 'show', 'ncols', 'figsize']

# the name of the plotted value in the tidy data, and its axis label
VALUE_COLUMNS = {'accuracy': ('Accuracy', 'Accuracy'),
                 'temporal': ('Temporal clustering score',
                              'Temporal clustering score'),
                 'fingerprint': ('Clustering Score', 'Clustering score'),
                 'fingerprint_temporal': ('Clustering Score',
                                          'Clustering score'),
                 'precision': ('Precision', 'Precision'),
                 'distinctiveness': ('Distinctiveness', 'Distinctiveness')}

# analyses with one score per feature (one column of the results each)
FEATURE_ANALYSES = ['fingerprint', 'fingerprint_temporal', 'precision',
                    'distinctiveness']

# the columns of the tidy data of a custom analysis (built in this module)
CUSTOM_VALUE = 'Value'
CUSTOM_INDEX = 'Index'

KDE_LINESTYLES = ['-', '--', ':', '-.']

# seaborn functions that take errorbar= (and used to take ci=)
ERRORBAR_FUNCTIONS = ['lineplot', 'barplot']

_KWARG_ERRORS = ('unexpected keyword argument', 'has no property',
                 'got multiple values for keyword argument')


def plot(results, subjgroup=None, subjname='Subject Group', listgroup=None,
         listname='List', subjconds=None, listconds=None, plot_type=None,
         plot_style=None, title=None, legend=None, xlim=None, ylim=None,
         save_path=None, show=True, ax=None, ncols=None, figsize=None,
         xlabel=None, **kwargs):
    """
    General plot function that groups data by subject/list number and performs analysis.

    Parameters
    ----------
    results : quail.FriedEgg, or a list or nested list of them
        Object containing results. A list ``[a, b, ...]`` is drawn as one
        figure with one panel per FriedEgg in a single row. A nested list
        ``[[a, b], [c, d]]`` (what ``quail.analyze`` returns for several
        eggs and several analyses) is drawn as a grid with one row of panels
        per inner list. See "Lists of results" below for how the other
        arguments are given per panel.

    subjgroup : list of strings or ints
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects

    subjname : string
        Name of the subject grouping variable

    listgroup : list of strings or ints
        How to group the lists of the results before plotting: one label per
        list (per row of a subject in the FriedEgg), shared by all subjects,
        or a list of such lists, one per subject. The rows of each subject
        that have the same label are averaged (ignoring NaNs) and plotted as
        one list group (rows labeled None belong to no group and are not
        plotted), which for the analyses of quail gives the same
        numbers as passing ``listgroup`` to ``analyze`` (without
        permutations). It therefore needs results with one row per list,
        i.e. analyzed without a ``listgroup``; a ValueError is raised if the
        number of labels does not match the number of rows of a subject
        (unless the results are already grouped by exactly these labels, in
        which case nothing is done). By default the list groups that are
        plotted are the rows of the FriedEgg, i.e. the ones given as
        ``listgroup`` to ``analyze``. The FriedEgg is not changed.

    listname : string
        Name of the list grouping variable

    subjconds : list
        List of subject hues (str) to plot

    listconds : list
        List of list hues (str) to plot

    plot_type : string
        Specifies the type of plot. If list (default), the list groupings
        (the ``listgroup`` given to ``analyze``, or given here) will
        determine the plot grouping. If subject, the subject groupings (subjgroup) will
        determine the plot grouping. If split (accuracy and temporal
        plots, precision and distinctiveness with one feature,
        and custom analyses with one number per list), both the list groups
        and subjgroup will determine the plot groupings (for fingerprint
        plots, 'split' draws one violin, bar, ... per feature over all rows
        of the results, without separating the groups; 'split' raises a
        ValueError for accuracy by position group and for precision and
        distinctiveness with several features, whose x axis is taken by the
        position groups or features). If grid, a figure with one small panel
        per subject is drawn: each panel is the 'list' plot of that
        subject's data with the subject id as its title, the panels share
        their axes, and an array of axes is returned (see ``ncols``,
        ``figsize`` and Returns; fingerprints are drawn as bars unless
        plot_style is given, because a subject has only one score per
        feature and list group, and with plot_style='kde' the curves of a
        panel are drawn over all of that subject's rows, so analyze without
        a ``listgroup`` to have one score per list; ``subjgroup`` is not used, ``title`` becomes
        the title of the whole figure, and ``ax`` cannot be given). Any
        other value raises a ValueError.

    plot_style : string
        Specifies the style of the plot.  This works for accuracy, temporal,
        fingerprint, precision and distinctiveness plots and for custom
        analyses that return one number per list. The plot style can be bar
        (default for accuracy, temporal and custom plots), violin (default
        for fingerprint, precision and distinctiveness plots), swarm or kde.
        Accuracy by position group (``posgroup`` of ``analyze``) is drawn
        with the position groups on the x axis, in the order of the columns
        of the results, and one color per list group ('list') or subject
        group ('subject'). Precision and distinctiveness are drawn like
        fingerprints, with the features on the x axis, if there are several
        features, and like accuracy if there is one (a single bar or violin
        then has no tick label). A custom analysis is drawn like accuracy if
        its function returned one number per list, and otherwise as lines
        against the column labels of the results (like spc; the x axis is
        labeled 'Index' unless ``xlabel`` is given); the y axis is
        labeled with the name of the function. 'kde' draws overlaid kernel
        density curves of the scores over the rows of the FriedEgg (one row
        per subject and list group): for fingerprints (and accuracy by
        position group, and precision and distinctiveness with several
        features), one curve per feature or position group
        (and, if there are several list groups (plot_type='list') or subject
        groups (plot_type='subject'), one line style per group); for
        the other results that plot_style applies to, one curve per list group ('list'),
        per subject group ('subject'), or per list group with one line style
        per subject group ('split'). 'kde' raises a ValueError for spc, pfr,
        pnr, lagcrp, irt and lagcrl results and for custom analyses with
        several values per list, which are always drawn as
        lines (for irt, lagcrl and custom analyses, so does any other
        plot_style; for the
        others, bar, violin and swarm are ignored). Any other value raises
        a ValueError.

    title : string
        The title of the plot

    legend : bool
        If True, a legend is plotted; if False, it is not. By default (None)
        a legend is plotted unless there is only one group (the legend of
        the features of a fingerprint 'kde' plot is always drawn by
        default).

    ylim : list of numbers
        A ymin/max can be specified by a list of the form [ymin, ymax]. By
        default the y axis of an inter-response time ('irt') plot starts at
        0 and ends where the data do.

    xlim : list of numbers
        A xmin/max can be specified by a list of the form [xmin, xmax]. By
        default, lag-CRP and lag-CRL plots span the lags that have data,
        'irt' plots span the output transitions that have data, and 'kde'
        plots span the range of the data. Positions, lags and output
        transitions get whole-number ticks.

    save_path : str
        Path to save out figure.  Include the file extension, e.g.
        save_path='figure.pdf'. A figure with several panels is saved once,
        as a whole.

    show : bool
        Has no effect: the figure is never shown by this function (call
        matplotlib.pyplot.show() to show it). Accepted so that existing
        calls keep working.

    ax : Matplotlib.Axes object or None
        A plot object to draw to. If None, matplotlib's current axes are
        used if a figure is open and figsize is not given; otherwise a new
        figure is made (see figsize). The title, limits and legend
        are applied to this axes object. For a list of results, a list (or
        numpy array) of axes of the same shape can be given; otherwise a new
        figure is made.

    xlabel : string
        Label of the x axis, instead of the one that the analysis gives it
        (e.g. the meaning of the values of a custom analysis that returns
        several values per list, whose x axis is labeled 'Index' by
        default).

    ncols : int
        Number of columns of panels for plot_type='grid' (default: 5, or
        the number of subjects if that is smaller).

    figsize : tuple of numbers
        (width, height) in inches of the figure that is made. Not used
        when ``ax`` is given. The defaults are sized for notebooks: 5 x 3.5
        for a single plot; 3.4 x 2.8 per panel for a list of results (e.g.
        10.2 x 2.8 for three panels in a row); and 1.9 x 1.6 per panel,
        plus 0.5 x 0.6 for the shared labels, for plot_type='grid'. For a
        single plot, figsize=None draws on the current figure if one is
        open (as matplotlib does) and makes a 5 x 3.5 figure otherwise.

    **kwargs
        All other keyword arguments are passed on to the seaborn function
        that draws the plot, which passes the ones it does not use itself on
        to matplotlib:

        - spc, pfr, pnr, lagcrp, irt and lagcrl results, and custom
          analyses with several values per list: ``seaborn.lineplot``
        - plot_style='bar' (default for accuracy and temporal results and
          for custom analyses with one number per list): ``seaborn.barplot``
        - plot_style='violin' (default for fingerprint, precision and
          distinctiveness results): ``seaborn.violinplot``
        - plot_style='swarm': ``seaborn.swarmplot``
        - plot_style='kde': ``seaborn.kdeplot``

        For example ``palette='magma'``, ``linewidth=3``, ``alpha=0.5``.
        Error bars (line and bar plots) are set with seaborn's ``errorbar``
        argument: the default is a 95% bootstrap confidence interval,
        ``errorbar='sd'`` gives standard deviations, ``errorbar='se'``
        standard errors, ``errorbar=('ci', 68)`` another confidence level
        and ``errorbar=None`` no error bars. seaborn's old ``ci`` argument
        is still accepted for line and bar plots: it is translated to
        ``errorbar`` with a DeprecationWarning. A keyword that neither
        seaborn nor matplotlib accepts raises a TypeError that names it.

    Lists of results
    ----------------
    When ``results`` is a list (or nested list), each keyword argument
    (other than save_path, show, ncols and figsize) is either one value used
    for every panel, or a list with the same shape as ``results`` holding
    one value per panel, e.g. ``quail.plot([spc, pfr], title=['SPC',
    'PFR'])``. The rule is:

    - a value that is not a list (a number, string, tuple, None, ...) is
      used for every panel;
    - a list must have the same shape as ``results`` (same length, and for
      a nested list the same length of every inner list) and is handed out
      one per panel; a list of any other shape raises a ValueError naming
      the keyword;
    - the exception is keywords whose value for a single plot is already a
      list (xlim, ylim, subjconds, listconds, subjgroup, listgroup, palette,
      order, hue_order, color, dashes, markers, sizes): a plain list of
      non-lists such as ``ylim=[0, 1]`` or ``palette=['red', 'blue']`` is
      one value used for every panel; to give one per panel pass a list of
      lists with the shape of ``results``, e.g. ``ylim=[[0, 1], [0, .5]]``
      for two panels (an entry can be None for the default). Write RGB
      colors as tuples so that they are not taken for per-panel lists.

    Returns
    ----------
    ax : matplotlib.axes.Axes, or numpy array of them
        The axes of the plot for a single FriedEgg. For a list of n
        FriedEggs, an array of n axes; for a nested list, a 2-D array with
        one row per inner list (if the inner lists differ in length, the
        unused positions hold hidden axes, or None if ``ax`` was given). For
        plot_type='grid', a 1-D array with one axes per subject, in order.

    """

    if isinstance(results, (list, tuple, np.ndarray)):
        options = dict(subjgroup=subjgroup, subjname=subjname,
                       listgroup=listgroup, listname=listname,
                       subjconds=subjconds, listconds=listconds,
                       plot_type=plot_type, plot_style=plot_style,
                       title=title, legend=legend, xlim=xlim, ylim=ylim,
                       ax=ax, xlabel=xlabel)
        options.update(kwargs)
        return _plot_panels(results, options, save_path=save_path,
                            figsize=figsize)

    if plot_type == 'grid':
        return _plot_grid(results, subjname=subjname, listgroup=listgroup,
                          listname=listname, subjconds=subjconds, listconds=listconds,
                          plot_style=plot_style, title=title, legend=legend,
                          xlim=xlim, ylim=ylim, save_path=save_path, ax=ax,
                          ncols=ncols, figsize=figsize, xlabel=xlabel,
                          **kwargs)

    new_figure = None
    if ax is None and (figsize is not None or not plt.get_fignums()):
        new_figure, ax = plt.subplots(figsize=figsize or DEFAULT_FIGSIZE,
                                      layout='constrained')

    try:
        ax = _plot_one(results, subjgroup=subjgroup, subjname=subjname,
                       listgroup=listgroup, listname=listname,
                       subjconds=subjconds, listconds=listconds,
                       plot_type=plot_type, plot_style=plot_style,
                       title=title, legend=legend, xlim=xlim, ylim=ylim,
                       ax=ax, xlabel=xlabel, **kwargs)
    except Exception:
        # do not leave the figure made here behind
        if new_figure is not None:
            plt.close(new_figure)
        raise
    if new_figure is not None and _has_feature_axis(results, plot_style):
        # feature names overlap in a figure of the default width
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right',
                 rotation_mode='anchor')

    if save_path:
        _save(ax.figure, save_path)

    return ax


# the rc settings seaborn.set_palette changes
PALETTE_RC_KEYS = ('axes.prop_cycle', 'patch.facecolor')


@contextlib.contextmanager
def _rc_keys(keys, values=None):
    """
    Restores the rc settings `keys` on exit (after setting `values`, if given)

    Only these settings are put back.  matplotlib.rc_context puts back every
    setting, including 'interactive': when the first figure of a session is
    made inside it, the backend is chosen there and, in Jupyter, turns
    interactive mode on; leaving the context turned it off again, and no
    later figure of the session was displayed.
    """
    saved = {key: mpl.rcParams[key] for key in keys}
    try:
        if values:
            mpl.rcParams.update(values)
        yield
    finally:
        for key, value in saved.items():
            mpl.rcParams[key] = value


def _save(fig, save_path):
    with _rc_keys(('pdf.fonttype',), {'pdf.fonttype': 42}):
        fig.savefig(save_path)


def _is_line_plot(results):
    """True for results drawn as lines over positions, lags or indices."""
    return (results.analysis in LINE_ANALYSES or
            (results.analysis == 'custom' and results.data.shape[1] > 1))


def _category(results):
    """
    The name of the tidy column on the x axis of results that have one score
    per feature or position group (several columns), or None: 'Feature' for
    fingerprints, and for precision and distinctiveness with more than one
    feature; 'Position group' for accuracy by position group (posgroup).
    """
    several = results.data.shape[1] > 1
    if results.analysis in ['fingerprint', 'fingerprint_temporal']:
        return 'Feature'
    if results.analysis in ['precision', 'distinctiveness'] and several:
        return 'Feature'
    if results.analysis == 'accuracy' and several:
        return 'Position group'
    return None


def _value(results):
    """The tidy column that holds the plotted value, and its axis label."""
    if results.analysis == 'custom':
        meta = getattr(results, 'meta', None) or {}
        return CUSTOM_VALUE, str(meta.get('analysis_function') or 'Value')
    return VALUE_COLUMNS[results.analysis]


def _what(results):
    """How these results are named in error messages."""
    if results.analysis == 'accuracy' and results.data.shape[1] > 1:
        return 'accuracy by position group'
    if results.analysis == 'custom' and results.data.shape[1] > 1:
        return 'custom (several values per list)'
    return str(results.analysis)


def _seaborn_function(results, plot_style):
    """The seaborn function that draws these results in this style."""
    if _is_line_plot(results):
        return sns.lineplot
    if plot_style is None:
        plot_style = ('violin' if results.analysis in FEATURE_ANALYSES
                      else 'bar')
    return {'bar': sns.barplot,
            'swarm': sns.swarmplot,
            'violin': sns.violinplot,
            'kde': sns.kdeplot}[plot_style]


def _check_type_and_style(results, plot_type, plot_style, pooled=False):
    """Raise ValueError for a plot_type or plot_style that cannot be drawn."""
    analysis = _what(results)
    line_plot = _is_line_plot(results)
    valid_types = LINE_PLOT_TYPES if line_plot else PLOT_TYPES
    if plot_type is not None and plot_type not in valid_types:
        raise ValueError("plot_type " + repr(plot_type) + " is not valid for " +
                         str(analysis) + " plots. plot_type must be "
                         "one of: " + ", ".join(repr(t) for t in valid_types))
    category = _category(results)
    if (plot_type == 'split' and not pooled and category is not None and
            results.analysis not in ['fingerprint', 'fingerprint_temporal']):
        raise ValueError("plot_type 'split' is not valid for " + analysis +
                         " plots: the x axis shows the " + category.lower() +
                         "s, so the bars can be split by the list groups "
                         "(plot_type='list') or by the subject groups "
                         "(plot_type='subject'), not by both")
    if plot_style is not None and plot_style not in PLOT_STYLES:
        raise ValueError("plot_style " + repr(plot_style) + " is not valid. "
                         "plot_style must be one of: " +
                         ", ".join(repr(s) for s in PLOT_STYLES))
    if plot_style == 'kde' and (line_plot or (
            results.analysis not in VALUE_COLUMNS and
            results.analysis != 'custom')):
        raise ValueError("plot_style 'kde' is not valid for " + str(analysis) +
                         " plots: a kernel density plot needs one score per "
                         "subject and list (accuracy, temporal, fingerprint, "
                         "precision or distinctiveness results, or a custom "
                         "analysis that returns one number per list)")
    if (plot_style is not None and line_plot and
            results.analysis not in STYLE_IGNORING_ANALYSES):
        raise ValueError("plot_style " + repr(plot_style) + " is not valid "
                         "for " + str(analysis) + " plots, which are always "
                         "drawn as lines: plot_style applies to accuracy, "
                         "temporal, fingerprint, precision and "
                         "distinctiveness results and to custom analyses "
                         "that return one number per list (leave it out, or "
                         "for a list of results give one plot_style per "
                         "panel, with None for this one)")


def _tidy_custom(data, subjname, listname, subjgroup):
    """
    Long table of the results of a custom analysis (helpers.format2tidy has
    no table for them): one row per value, with the columns 'Subject',
    `listname`, 'Value', `subjname` and, if the function returned several
    values per list, 'Index' (the column label of the value).
    """
    several = data.shape[1] > 1
    reserved = [CUSTOM_VALUE] + ([CUSTOM_INDEX] if several else [])
    if subjname == listname:
        raise ValueError('subjname and listname must be different, both are '
                         '%r' % (subjname,))
    for name in (subjname, listname):
        if name in reserved:
            raise ValueError('%r cannot be used as subjname or listname: the '
                             'table of results already has a column with '
                             'that name' % (name,))
    nrows, ncols = data.shape
    subjects = pd.Series(np.repeat(np.asarray(
        data.index.get_level_values(0), dtype=object), ncols))
    lists = np.repeat(np.asarray(data.index.get_level_values(1), dtype=object),
                      ncols)
    group_of = dict(zip(subjects.unique(), subjgroup))
    groups = subjects.map(group_of)

    columns = {}
    if subjname == 'Subject':
        columns[subjname] = groups.values
    elif listname != 'Subject':
        columns['Subject'] = subjects.values
    columns[listname] = lists
    columns[CUSTOM_VALUE] = np.asarray(data.values, dtype=float).ravel()
    columns[subjname] = groups.values
    if several:
        columns[CUSTOM_INDEX] = list(data.columns) * nrows
    tidy = pd.DataFrame(columns)
    # labels keep the type they would have in the tables of format2tidy
    return tidy.infer_objects()


def _regroup_lists(data, listgroup):
    """
    The rows of every subject averaged within the list groups of `listgroup`
    (one label per row of a subject, or one such list per subject).
    """
    subjects = np.asarray(data.index.get_level_values(0), dtype=object)
    order = list(pd.unique(subjects))
    groups = list(listgroup)
    nested = len(groups) > 0 and all(
        isinstance(g, (list, tuple, np.ndarray)) for g in groups)
    if nested and len(groups) != len(order):
        raise ValueError("listgroup has labels for " + str(len(groups)) +
                         " subject(s), and the results have " +
                         str(len(order)) + " subject(s)")
    if not nested:
        current = list(data.index.get_level_values(1))
        if (any(np.sum(subjects == s) != len(groups) for s in order) and
                len(current) > 0 and
                set(str(g) for g in groups if not pd.isna(g)) ==
                set(map(str, current))):
            # already grouped by these labels (by analyze)
            return data
        groups = [groups] * len(order)

    labels = np.empty(len(subjects), dtype=object)
    for subject, group in zip(order, groups):
        rows = np.flatnonzero(subjects == subject)
        if len(rows) != len(group):
            raise ValueError(
                "listgroup has " + str(len(group)) + " label(s) and subject " +
                repr(subject) + " has " + str(len(rows)) + " row(s) in these "
                "results: to group lists when plotting, give one label per "
                "list and use results that were analyzed without a "
                "listgroup (or pass listgroup to analyze() instead)")
        labels[rows] = list(group)

    # rows labeled None (or NaN) belong to no group and are dropped
    grouped = data.groupby([subjects, labels], sort=False).mean()
    grouped.index = grouped.index.set_names(list(data.index.names))
    return grouped


def _integer_ticks(ax):
    """Positions, lags and output transitions are whole numbers."""
    ax.xaxis.set_major_locator(MaxNLocator(nbins='auto', steps=[1, 2, 5, 10],
                                           integer=True))


def _translate_ci(kwargs, func_name):
    """seaborn's old ci= argument, as the errorbar= argument that replaced it."""
    if 'ci' not in kwargs or func_name not in ERRORBAR_FUNCTIONS:
        return kwargs
    kwargs = dict(kwargs)
    ci = kwargs.pop('ci')
    if 'errorbar' in kwargs:
        raise TypeError("quail.plot() got both ci= and errorbar=. ci= is "
                        "seaborn's old name for errorbar=: pass only "
                        "errorbar=")
    if ci is None or isinstance(ci, str):
        errorbar = ci
    else:
        errorbar = ('ci', ci)
    warnings.warn("The ci= argument was removed from seaborn; quail.plot "
                  "passed it on as errorbar=" + repr(errorbar) + ". Use "
                  "errorbar= instead (e.g. errorbar='sd', errorbar=('ci', 95)"
                  " or errorbar=None).", DeprecationWarning, stacklevel=4)
    kwargs['errorbar'] = errorbar
    return kwargs


def _keyword_error(error, kwargs, func_name):
    """
    The TypeError to raise for a keyword that seaborn/matplotlib rejected, or
    None if `error` is about something else.
    """
    message = str(error)
    if not any(phrase in message for phrase in _KWARG_ERRORS):
        return None
    passed = [key for key in kwargs if key != 'ax']
    if not passed:
        return None
    quoted = re.findall(r"'(\w+)'", message)
    names = [key for key in passed if key in quoted]

    where = ("quail.plot's own keyword arguments are: " +
             ", ".join(QUAIL_PLOT_KWARGS) + ". All other keyword arguments "
             "(here: " + ", ".join(passed) + ") are passed to seaborn." +
             func_name + ", which passes the ones it does not use on to "
             "matplotlib.")
    if 'got multiple values' in message and names:
        text = ("quail.plot() cannot pass " +
                ", ".join(repr(n) for n in names) + " to seaborn." +
                func_name + " because quail.plot sets it itself. ")
    elif names:
        text = ("quail.plot() got an unexpected keyword argument " +
                ", ".join(repr(n) for n in names) + ": it is not an "
                "argument of quail.plot, of seaborn." + func_name + " or of "
                "the matplotlib objects that it draws. ")
    else:
        text = ("quail.plot() got a keyword argument that seaborn." +
                func_name + " or matplotlib did not accept (it could not be "
                "identified). ")
    return TypeError(text + where + " (The original error was: " +
                     type(error).__name__ + ": " + message + ")")


def _draw_single_value(data, plot_func, y, ylabel, plot_type, listname,
                       subjname, **kwargs):
    """Accuracy and temporal clustering: one value per subject and list."""
    if plot_type == 'list':
        ax = plot_func(data=data, x=listname, y=y, hue=listname, legend=False, **kwargs)
    elif plot_type == 'subject':
        ax = plot_func(data=data, x=subjname, y=y, **kwargs)
    elif plot_type == 'split':
        ax = plot_func(data=data, x=subjname, y=y, hue=listname, **kwargs)

    ax.set_ylabel(ylabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel(ax.get_xlabel(), fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_category(data, plot_func, x, y, ylabel, order, plot_type, listname,
                   subjname, legend, **kwargs):
    """
    One group of bars (violins, ...) per level of `x` (position groups or
    features, in the order `order`), colored by list group ('list') or
    subject group ('subject').
    """
    kwargs.setdefault('order', order)
    hue = {'list': listname, 'subject': subjname}.get(plot_type)
    if hue is None:
        ax = plot_func(data=data, x=x, y=y, **kwargs)
    else:
        ax = plot_func(data=data, x=x, y=y, hue=hue, legend=legend, **kwargs)

    ax.set_ylabel(ylabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel(x, fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_custom_lines(data, ylabel, plot_type, listname, subjname, **kwargs):
    """A custom analysis with several values per list, against their labels."""
    hue = subjname if plot_type == 'subject' else listname
    ax = sns.lineplot(data=data, x=CUSTOM_INDEX, y=CUSTOM_VALUE, hue=hue,
                      **kwargs)
    if pd.api.types.is_numeric_dtype(data[CUSTOM_INDEX]):
        if pd.api.types.is_integer_dtype(data[CUSTOM_INDEX]):
            _integer_ticks(ax)
        if data[CUSTOM_INDEX].min() < data[CUSTOM_INDEX].max():
            ax.set_xlim(data[CUSTOM_INDEX].min(), data[CUSTOM_INDEX].max())

    ax.set_ylabel(ylabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel(CUSTOM_INDEX, fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_fingerprint(data, plot_func, plot_type, listname, subjname, legend,
                      **kwargs):
    if plot_type == 'list':
        ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=listname, legend=legend, **kwargs)
    elif plot_type == 'subject':
        ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=subjname, legend=legend, **kwargs)
    else:
        ax = plot_func(data=data, x="Feature", y="Clustering Score", **kwargs)

    ax.set_ylabel("Clustering score", fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel("Feature", fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_fingerprint_temporal(data, plot_func, plot_type, listname, subjname,
                               **kwargs):
    order = list(data['Feature'].unique())
    if plot_type == 'list':
        ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=listname, order=order, **kwargs)
    elif plot_type == 'subject':
        ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=subjname, order=order, **kwargs)
    else:
        ax = plot_func(data=data, x="Feature", y="Clustering Score", order=order, **kwargs)

    ax.set_ylabel("Clustering score", fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel("Feature", fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_spc(data, plot_type, listname, subjname, **kwargs):
    hue = subjname if plot_type == 'subject' else listname
    ax = sns.lineplot(data = data, x="Position", y="Proportion Recalled", hue=hue, **kwargs)
    _integer_ticks(ax)
    ax.set_xlim(0, data['Position'].max())

    ax.set_ylabel("Proportion recalled", fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel("Position", fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_irt(data, plot_type, listname, subjname, **kwargs):
    """Inter-response time against output transition (1 = first to second)."""
    hue = subjname if plot_type == 'subject' else listname
    x, y = "Output transition", "Inter-response time (s)"
    ax = sns.lineplot(data=data, x=x, y=y, hue=hue, **kwargs)
    _integer_ticks(ax)

    # by default, show every transition that has data
    known = data.loc[data[y].notna(), x]
    if len(known) > 0 and known.max() > 1:
        ax.set_xlim(1, known.max())

    # times start at 0; the top is where the data (of this panel and of the
    # panels that share its y axis) end
    ax.set_autoscaley_on(True)
    ax.autoscale_view(scalex=False)
    top = ax.get_ylim()[1]
    if top > 0:
        ax.set_ylim(0, top)

    ax.set_ylabel(y, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel(x, fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_pnr(data, plot_type, listname, subjname, position, list_length,
              **kwargs):
    hue = subjname if plot_type == 'subject' else listname
    ax = sns.lineplot(data = data, x="Position", y='Probability of Recall: Position ' + str(position), hue=hue, **kwargs)
    _integer_ticks(ax)
    ax.set_xlim(0,list_length-1)

    ax.set_ylabel('Probability of recall: position ' + str(position), fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel("Position", fontsize=DEFAULT_LABEL_FONTSIZE)
    return ax


def _draw_lagcrp(data, plot_type, listname, subjname, legend,
                 analysis='lagcrp', **kwargs):
    """Lag-CRP, and lag-CRL (inter-response time by lag), which looks alike."""
    hue = subjname if plot_type == 'subject' else listname
    y, ylabel = LAG_COLUMNS[analysis]

    # negative and positive lags are drawn as separate lines (there is no
    # lag of 0); only the first set of lines goes in the legend
    ax = sns.lineplot(data=data[data['Position']<0], x="Position", y=y,
                      hue=hue, legend='auto' if legend else False,
                      **kwargs)
    kwargs = dict(kwargs, ax=ax)
    sns.lineplot(data=data[data['Position']>0], x="Position", y=y,
                 hue=hue, legend=False, **kwargs)

    # by default, show every lag that has data
    lags = data.loc[data[y].notna(), 'Position']
    if len(lags) == 0:
        lags = data['Position']
    _integer_ticks(ax)
    if len(lags) > 0:
        max_lag = max(abs(lags.min()), abs(lags.max()))
        if max_lag > 0:
            ax.set_xlim(-max_lag, max_lag)
    ax.set_ylabel(ylabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_xlabel("Lag", fontsize=DEFAULT_LABEL_FONTSIZE)

    return ax


def _draw_kde(data, value, label, category, plot_type, listname, subjname,
              legend, **kwargs):
    """
    Overlaid kernel density curves of the scores (column `value`) over the
    rows of the data: one color per level of `hue`, one line style per
    level of `style`. `category` is the column of features or position
    groups, if there is one.
    """
    if category is not None:
        hue = category
        style = {'list': listname, 'subject': subjname}.get(plot_type)
    else:
        hue = subjname if plot_type == 'subject' else listname
        style = subjname if plot_type == 'split' else None

    ax = kwargs.pop('ax', None)
    if ax is None:
        ax = plt.gca()

    data = data[data[value].notna()]
    levels = kwargs.pop('hue_order', None)
    if levels is None:
        levels = list(pd.unique(data[hue]))
    palette = kwargs.pop('palette', None)
    if not isinstance(palette, dict):
        colors = sns.color_palette(DEFAULT_PALETTE if palette is None
                                   else palette, len(levels))
        palette = dict(zip(levels, colors))
    styles = list(pd.unique(data[style])) if style is not None else [None]

    # curves stop at the smallest and largest score, and each one is a
    # density in its own right (not scaled by the size of its group)
    kwargs.setdefault('cut', 0)
    kwargs.setdefault('common_norm', False)

    for i, style_level in enumerate(styles):
        subset = data if style is None else data[data[style] == style_level]
        kws = dict(kwargs)
        if len(styles) > 1:
            kws.setdefault('linestyle', KDE_LINESTYLES[i % len(KDE_LINESTYLES)])
        sns.kdeplot(data=subset, x=value, hue=hue, hue_order=levels,
                    palette=palette, legend=False, ax=ax, **kws)

    if len(data) > 0 and data[value].min() < data[value].max():
        ax.set_xlim(data[value].min(), data[value].max())
    ax.set_xlabel(label, fontsize=DEFAULT_LABEL_FONTSIZE)
    ax.set_ylabel("Density", fontsize=DEFAULT_LABEL_FONTSIZE)

    if legend:
        handles = [Line2D([], [], color=palette[level]) for level in levels]
        labels = [str(level) for level in levels]
        if len(styles) > 1:
            # a second block, headed by the name of the grouping variable
            handles.append(Line2D([], [], linestyle='none'))
            labels.append(str(style))
            for i, style_level in enumerate(styles):
                handles.append(Line2D([], [], color='k', linestyle=kwargs.get(
                    'linestyle', KDE_LINESTYLES[i % len(KDE_LINESTYLES)])))
                labels.append(str(style_level))
        ax.legend(handles, labels, title=str(hue))

    return ax


def _plot_one(results, subjgroup=None, subjname='Subject Group',
              listgroup=None, listname='List', subjconds=None, listconds=None,
              plot_type=None, plot_style=None, title=None, legend=None,
              xlim=None, ylim=None, ax=None, xlabel=None, _pooled=False,
              **kwargs):
    """
    Draw one FriedEgg on one axes and return the axes. `_pooled` (used by
    plot_type='grid') draws the scores of all rows without grouping them.
    """

    # check the plot type and style before drawing anything
    if plot_type == 'grid':
        raise ValueError("plot_type 'grid' makes a figure of its own: it "
                         "cannot be drawn in one panel of a list of results")
    _check_type_and_style(results, plot_type, plot_style, pooled=_pooled)
    if plot_type is None:
        plot_type = 'list'
    if _pooled:
        plot_type = 'split'

    plot_func = _seaborn_function(results, plot_style)
    kwargs = _translate_ci(kwargs, plot_func.__name__)
    # what the user passed, for error messages (a default is added below)
    user_kwargs = dict(kwargs)
    if plot_func.__name__ in ERRORBAR_FUNCTIONS and 'seed' not in kwargs:
        # bootstrapped error bars are random: a fixed seed makes a figure
        # come out the same every time (pass seed= to change it)
        kwargs = dict(kwargs, seed=0)

    # the data to plot: a subset is taken below without changing `results`
    data = results.data

    # 'Temporal', the old name of the serial position feature, is accepted
    # for 'temporal' in arguments that list features (with a warning)
    if results.analysis == 'fingerprint' and 'Temporal' not in list(data.columns):
        for name in ('order', 'hue_order'):
            if isinstance(kwargs.get(name), (list, tuple)):
                kwargs[name] = old_temporal_alias(kwargs[name], name)

    if data.shape[1] == 0:
        raise ValueError("There is nothing to plot: these " +
                         str(results.analysis) + " results have no columns")

    # list groups given here: average each subject's rows within them (by
    # default the rows of the results are plotted as they are)
    if listgroup is not None:
        data = _regroup_lists(data, listgroup)

    # if no subject grouping, each subject is its own group
    subjgroup = subjgroup if subjgroup is not None else data.index.levels[0].values

    if subjconds:
        # make sure its a list
        if type(subjconds) is not list:
            subjconds=[subjconds]

        # slice
        idx = pd.IndexSlice
        data = data.sort_index().loc[idx[subjconds, :],:]

        # filter subjgroup
        subjgroup = list(filter(lambda x: x in subjconds, subjgroup))

    if listconds:
        # make sure its a list
        if type(listconds) is not list:
            listconds=[listconds]

        # slice
        idx = pd.IndexSlice
        data = data.sort_index().loc[idx[:, listconds],:]

    # convert to tiny and format for plotting
    if results.analysis == 'custom':
        # format2tidy has no table for custom analyses
        tidy_data = _tidy_custom(data, subjname, listname, subjgroup)
    else:
        tidy_data = format2tidy(data, subjname, listname, subjgroup, analysis=results.analysis, position=results.position)
    category = _category(results)

    # Auto-suppress legend if only one group and user didn't specify
    if legend is None:
        legend = True
        if plot_type == 'list' and listname in tidy_data:
            if len(tidy_data[listname].unique()) <= 1:
                legend = False
        elif plot_type == 'subject' and subjname in tidy_data:
            if len(tidy_data[subjname].unique()) <= 1:
                legend = False
        # the legend of a density plot of fingerprints (or of other scores
        # per feature or position group) names the features (groups)
        if plot_func is sns.kdeplot and category is not None:
            legend = True

    # what there was before drawing, so that a failed plot can be undone
    figures_before = set(plt.get_fignums())
    target = ax
    if target is None and figures_before:
        target = plt.gca()
    children_before = list(target.get_children()) if target is not None else []

    if ax is not None:
        kwargs['ax']=ax

    # plot! The default palette applies only while drawing: the rc settings
    # it changes (the color cycle) are restored afterwards
    try:
        with _rc_keys(PALETTE_RC_KEYS):
            # one color per group, spread over the whole palette so that
            # two or three groups are easy to tell apart
            hue_column = subjname if plot_type == 'subject' else listname
            n_groups = (tidy_data[hue_column].nunique()
                        if hue_column in tidy_data else 1)
            if n_groups > 1:
                sns.set_palette(sns.color_palette(DEFAULT_PALETTE, n_groups))
            else:
                sns.set_palette(DEFAULT_PALETTE)
            if plot_func is sns.kdeplot:
                y, ylabel = _value(results)
                ax = _draw_kde(tidy_data, y, ylabel, category, plot_type, listname, subjname, legend, **kwargs)
            elif results.analysis == 'custom' and plot_func is sns.lineplot:
                ax = _draw_custom_lines(tidy_data, _value(results)[1], plot_type, listname, subjname, **kwargs)
            elif (results.analysis in ['accuracy', 'precision', 'distinctiveness']
                  and category is not None):
                # one score per position group or feature
                y, ylabel = _value(results)
                ax = _draw_category(tidy_data, plot_func, category, y, ylabel, list(data.columns), plot_type, listname, subjname, legend, **kwargs)
            elif results.analysis in ['accuracy', 'temporal', 'custom',
                                      'precision', 'distinctiveness']:
                y, ylabel = _value(results)
                ax = _draw_single_value(tidy_data, plot_func, y, ylabel, plot_type, listname, subjname, **kwargs)
                if (results.analysis in ['precision', 'distinctiveness'] and
                        len(ax.get_xticks()) <= 1):
                    # one feature and one group: the name of the only group
                    # on the x axis says nothing
                    # (the tick stays: seaborn counts the ticks of axes
                    # that share their x axis, as in a grid of subjects)
                    ax.xaxis.set_major_formatter(NullFormatter())
                    ax.tick_params(axis='x', length=0)
                    ax.set_xlabel('')
            elif results.analysis=='fingerprint':
                ax = _draw_fingerprint(tidy_data, plot_func, plot_type, listname, subjname, legend, **kwargs)
            elif results.analysis=='fingerprint_temporal':
                ax = _draw_fingerprint_temporal(tidy_data, plot_func, plot_type, listname, subjname, **kwargs)
            elif results.analysis=='spc':
                ax = _draw_spc(tidy_data, plot_type, listname, subjname, **kwargs)
            elif results.analysis=='pfr' or results.analysis=='pnr':
                ax = _draw_pnr(tidy_data, plot_type, listname, subjname, position=results.position, list_length=results.list_length,  **kwargs)
            elif results.analysis=='irt':
                ax = _draw_irt(tidy_data, plot_type, listname, subjname, **kwargs)
            elif results.analysis in LAG_COLUMNS:
                ax = _draw_lagcrp(tidy_data, plot_type, listname, subjname, legend, analysis=results.analysis, **kwargs)
            else:
                raise ValueError("Did not recognize analysis.")

            sns.despine(ax=ax, top=True, right=True)
    except (TypeError, AttributeError) as error:
        better = _keyword_error(error, user_kwargs, plot_func.__name__)
        if better is None:
            raise
        # do not leave a half-drawn plot behind: close the figure if this
        # call made it, otherwise take what was drawn off the caller's axes
        if target is None:
            for number in set(plt.get_fignums()) - figures_before:
                plt.close(number)
        else:
            for child in target.get_children():
                if not any(child is old for old in children_before):
                    try:
                        child.remove()
                    except (NotImplementedError, ValueError):
                        pass
        raise better from error

    # add title
    if title:
        ax.set_title(title)

    if legend is False:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=DEFAULT_LABEL_FONTSIZE)

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    return ax


def _has_feature_axis(results, plot_style):
    """True if the x axis of this plot has one tick per feature."""
    return _category(results) == 'Feature' and plot_style != 'kde'


# lists and nested lists of results ------------------------------------------

def _is_result(x):
    return hasattr(x, 'analysis') and hasattr(x, 'data')


def _layout(results):
    """Rows of FriedEggs, and whether `results` was a nested list."""
    results = list(results)
    if len(results) == 0:
        raise ValueError("quail.plot() got an empty list of results")
    if all(_is_result(r) for r in results):
        return [results], False
    if all(isinstance(r, (list, tuple, np.ndarray)) for r in results):
        rows = [list(r) for r in results]
        if all(len(row) > 0 and all(_is_result(r) for r in row) for row in rows):
            return rows, True
    raise TypeError("quail.plot() takes a FriedEgg, a list of FriedEggs, or a "
                    "list of non-empty lists of FriedEggs")


def _has_shape(value, rows, nested, leaf_ok):
    """True if `value` is a (nested) list with one acceptable entry per panel."""
    if not isinstance(value, list):
        return False
    if not nested:
        return len(value) == len(rows[0]) and all(leaf_ok(v) for v in value)
    return (len(value) == len(rows) and
            all(isinstance(v, list) and len(v) == len(row) and
                all(leaf_ok(x) for x in v) for v, row in zip(value, rows)))


def _per_panel(name, value, rows, nested):
    """
    The value of keyword `name` for every panel, as rows of values (see the
    "Lists of results" section of the docstring of plot for the rule).
    """
    if name == 'ax' and isinstance(value, np.ndarray):
        value = value.tolist()
    same_for_all = [[value] * len(row) for row in rows]
    shape = (" x ".join(str(len(row)) for row in rows) if nested
             else str(len(rows[0])))
    kind = "nested list with rows of length " if nested else "list of length "

    if not isinstance(value, list):
        return same_for_all

    if name in LIST_VALUED_KWARGS:
        if not any(isinstance(v, list) for v in value):
            # e.g. ylim=[0, 1]: one value, for every panel
            return same_for_all
        if _has_shape(value, rows, nested,
                      lambda v: v is None or isinstance(v, (list, tuple, dict, str))):
            return value if nested else [value]
        raise ValueError("quail.plot() cannot hand out " + name + "=" +
                         repr(value) + " over the panels: to give one " +
                         name + " per panel, pass a " + kind + shape +
                         " (the shape of the results) with a list (or None) "
                         "for every panel; a plain list such as [0, 1] is "
                         "used for all panels")

    if _has_shape(value, rows, nested, lambda v: not isinstance(v, list)):
        return value if nested else [value]
    raise ValueError("quail.plot() cannot hand out " + name + "=" +
                     repr(value) + " over the panels: a list given for " +
                     name + " must be a " + kind + shape + " (the shape of "
                     "the results), with one value per panel")


def _plot_panels(results, options, save_path=None, figsize=None):
    """One panel per FriedEgg of a list (one row) or nested list (a grid)."""
    rows, nested = _layout(results)
    nrows, ncols = len(rows), max(len(row) for row in rows)

    for name in ['save_path', 'figsize']:
        if isinstance({'save_path': save_path, 'figsize': figsize}[name], list):
            raise ValueError(name + " belongs to the whole figure and cannot "
                             "be a list (figsize is a tuple)")

    panel_options = {name: _per_panel(name, value, rows, nested)
                     for name, value in options.items()}

    given = [a for row in panel_options['ax'] for a in row]
    own_figure = all(a is None for a in given)
    if not own_figure and any(a is None for a in given):
        raise ValueError("quail.plot() needs one axes per panel: for a list "
                         "of results, ax must be a list (or array) of axes "
                         "with the shape of the results, or None")
    if not own_figure and len(set(id(a) for a in given)) < len(given):
        raise ValueError("quail.plot() needs one axes per panel: for a list "
                         "of results, ax must be a list (or array) of "
                         "different axes with the shape of the results")

    axes = np.full((nrows, ncols), None, dtype=object)
    if own_figure:
        if figsize is None:
            figsize = (DEFAULT_PANEL_SIZE[0] * ncols,
                       DEFAULT_PANEL_SIZE[1] * nrows)
        fig, grid = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                                 layout='constrained')
        axes[:, :] = grid
    else:
        fig = given[0].figure
        for i, row in enumerate(panel_options['ax']):
            axes[i, :len(row)] = row

    try:
        for i, row in enumerate(rows):
            for j, result in enumerate(row):
                opts = {name: values[i][j]
                        for name, values in panel_options.items()}
                opts['ax'] = axes[i, j]
                _plot_one(result, **opts)
                if own_figure and _has_feature_axis(result, opts['plot_style']):
                    # feature names overlap in a panel of this width
                    plt.setp(axes[i, j].get_xticklabels(), rotation=30,
                             ha='right', rotation_mode='anchor')
            if own_figure:
                for j in range(len(row), ncols):
                    axes[i, j].set_visible(False)
    except Exception:
        if own_figure:
            plt.close(fig)
        raise

    if save_path:
        _save(fig, save_path)

    return axes if nested else axes[0]


# one panel per subject ------------------------------------------------------

def _plot_grid(results, subjname='Subject Group', listgroup=None,
               listname='List', subjconds=None, listconds=None, plot_style=None, title=None,
               legend=None, xlim=None, ylim=None, save_path=None, ax=None,
               ncols=None, figsize=None, xlabel=None, **kwargs):
    """plot_type='grid': a small 'list' plot of every subject's data."""
    if ax is not None:
        raise ValueError("plot_type 'grid' makes a figure of its own with one "
                         "panel per subject: ax cannot be given")
    _check_type_and_style(results, 'grid', plot_style)
    if plot_style is None and results.analysis in FEATURE_ANALYSES:
        # a subject has one score per feature and list group: too few for
        # the violins that fingerprints are drawn with otherwise
        plot_style = 'bar'

    subjects = list(pd.unique(results.data.index.get_level_values(0)))
    if subjconds:
        if type(subjconds) is not list:
            subjconds = [subjconds]
        subjects = [s for s in subjects if s in subjconds]
    if len(subjects) == 0:
        raise ValueError("plot_type 'grid': there are no subjects to plot")

    if ncols is None:
        ncols = DEFAULT_GRID_COLUMNS
    if int(ncols) != ncols or ncols < 1:
        raise ValueError("ncols must be a positive whole number, got " +
                         repr(ncols))
    ncols = min(int(ncols), len(subjects))
    nrows = int(math.ceil(len(subjects) / ncols))
    if figsize is None:
        figsize = (DEFAULT_GRID_PANEL_SIZE[0] * ncols + DEFAULT_GRID_MARGIN[0],
                   DEFAULT_GRID_PANEL_SIZE[1] * nrows + DEFAULT_GRID_MARGIN[1])

    # a density curve needs several scores, and a subject has one per list
    # group: the curves of a panel are drawn over all of that subject's rows
    # (per feature or position group: one curve each; otherwise: one curve)
    panel_type, pooled = 'list', False
    if plot_style == 'kde':
        if _category(results) is not None:
            pooled = True
        else:
            panel_type = 'subject'

    fig, grid = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False,
                             sharex=True, sharey=True, layout='constrained')
    fig.get_layout_engine().set(wspace=0.05)
    panels = grid.ravel()
    try:
        for i, (subject, panel) in enumerate(zip(subjects, panels)):
            # the first panel draws the legend, which is then moved to the
            # figure (the others would only repeat it)
            _plot_one(results, subjname=subjname, listgroup=listgroup,
                      listname=listname,
                      subjconds=[subject], listconds=listconds,
                      plot_type=panel_type, plot_style=plot_style,
                      title=str(subject), legend=legend if i == 0 else False,
                      xlim=xlim, ylim=ylim, ax=panel, xlabel=xlabel,
                      _pooled=pooled, **kwargs)
    except Exception:
        plt.close(fig)
        raise

    if plot_style == 'kde' and xlim is None:
        # the panels share their x axis: show the curves of all of them
        xdata = [line.get_xdata() for panel in panels for line in panel.lines]
        xdata = [x for x in xdata if len(x) > 0]
        if xdata:
            panels[0].set_xlim(min(np.min(x) for x in xdata),
                               max(np.max(x) for x in xdata))

    if xlim is None and results.analysis in ['irt', 'lagcrp', 'lagcrl']:
        # each panel set the shared x axis to the transitions/lags that it
        # has data for: show the ones that any panel has data for
        xdata = [line.get_xdata() for panel in panels for line in panel.lines]
        xdata = [np.asarray(x, dtype=float) for x in xdata if len(x) > 0]
        if xdata:
            furthest = max(np.nanmax(np.abs(x)) for x in xdata)
            if results.analysis == 'irt' and furthest > 1:
                panels[0].set_xlim(1, furthest)
            elif results.analysis != 'irt' and furthest > 0:
                panels[0].set_xlim(-furthest, furthest)

    # one label per axis and one legend for the whole figure
    xlabel, ylabel = panels[0].get_xlabel(), panels[0].get_ylabel()
    for panel in panels[:len(subjects)]:
        panel.set_xlabel('')
        panel.set_ylabel('')
    fig.supxlabel(xlabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    fig.supylabel(ylabel, fontsize=DEFAULT_LABEL_FONTSIZE)
    if title:
        fig.suptitle(title, fontsize=DEFAULT_LABEL_FONTSIZE)

    panel_legend = panels[0].get_legend()
    if panel_legend is not None:
        handles = panel_legend.legend_handles
        labels = [text.get_text() for text in panel_legend.get_texts()]
        legend_title = panel_legend.get_title().get_text()
        panel_legend.remove()
        fig.legend(handles, labels, title=legend_title,
                   loc='outside right upper')

    # panels left over in the last row are hidden; the panels above them
    # then carry the tick labels of their column
    for k in range(len(subjects), nrows * ncols):
        panels[k].set_visible(False)
        if k - ncols >= 0:
            panels[k - ncols].tick_params(labelbottom=True)
    # feature names do not fit side by side in small panels
    if _has_feature_axis(results, plot_style):
        for panel in panels[:len(subjects)]:
            panel.tick_params(axis='x', labelrotation=90)

    if save_path:
        _save(fig, save_path)

    return panels[:len(subjects)].copy()
