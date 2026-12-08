import pandas as pd
import seaborn as sns
from .helpers import format2tidy
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42

# Default font sizes
DEFAULT_LABEL_FONTSIZE = 14

# Colours used when the caller does not pass a palette
DEFAULT_PALETTE = "viridis"

PLOT_STYLES = ['bar', 'violin', 'swarm']
PLOT_TYPES = ['list', 'subject', 'split']
LINE_PLOT_TYPES = ['list', 'subject']

# analyses drawn as lines over positions/lags (the others are drawn with
# plot_style, and also accept plot_type='split')
LINE_ANALYSES = ['spc', 'pfr', 'pnr', 'lagcrp']

def plot(results, subjgroup=None, subjname='Subject Group', listgroup=None,
         listname='List', subjconds=None, listconds=None, plot_type=None,
         plot_style=None, title=None, legend=None, xlim=None, ylim=None,
         save_path=None, show=True, ax=None, **kwargs):
    """
    General plot function that groups data by subject/list number and performs analysis.

    Parameters
    ----------
    results : quail.FriedEgg
        Object containing results

    subjgroup : list of strings or ints
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects

    subjname : string
        Name of the subject grouping variable

    listgroup : list of strings or ints
        String/int variables indicating how to group over list.  Must be
        the length of the number of lists

    listname : string
        Name of the list grouping variable

    subjconds : list
        List of subject hues (str) to plot

    listconds : list
        List of list hues (str) to plot

    plot_type : string
        Specifies the type of plot. If list (default), the list groupings (listgroup)
        will determine the plot grouping. If subject, the subject groupings
        (subjgroup) will determine the plot grouping. If split (accuracy,
        temporal and fingerprint plots only), both listgroup and subjgroup
        will determine the plot groupings. Any other value raises a
        ValueError.

    plot_style : string
        Specifies the style of the plot.  This currently works only for
        accuracy, temporal and fingerprint plots. The plot style can be bar
        (default for accuracy and temporal plots), violin (default for
        fingerprint plots) or swarm. Any other value raises a ValueError.

    title : string
        The title of the plot

    legend : bool
        If True, a legend is plotted; if False, it is not. By default (None)
        a legend is plotted unless there is only one group.

    ylim : list of numbers
        A ymin/max can be specified by a list of the form [ymin, ymax]

    xlim : list of numbers
        A xmin/max can be specified by a list of the form [xmin, xmax]. By
        default, lag-CRP plots span the lags that have data.

    save_path : str
        Path to save out figure.  Include the file extension, e.g.
        save_path='figure.pdf'

    show : bool
        Currently has no effect (the figure is never shown by this function:
        call matplotlib.pyplot.show() to show it). Kept so that existing
        calls keep working.

    ax : Matplotlib.Axes object or None
        A plot object to draw to. If None, matplotlib's current axes are
        used (and created if there are none). The title, limits and legend
        are applied to this axes object.

    **kwargs
        Passed on to the seaborn plotting function (e.g. palette).

    Returns
    ----------
    ax : matplotlib.Axes.Axis
        An axis handle for the figure

    """

    # check the plot type and style before drawing anything
    line_plot = results.analysis in LINE_ANALYSES
    valid_types = LINE_PLOT_TYPES if line_plot else PLOT_TYPES
    if plot_type is None:
        plot_type = 'list'
    elif plot_type not in valid_types:
        raise ValueError("plot_type " + repr(plot_type) + " is not valid for " +
                         str(results.analysis) + " plots. plot_type must be "
                         "one of: " + ", ".join(repr(t) for t in valid_types))
    if plot_style is not None and plot_style not in PLOT_STYLES:
        raise ValueError("plot_style " + repr(plot_style) + " is not valid. "
                         "plot_style must be one of: " +
                         ", ".join(repr(s) for s in PLOT_STYLES))

    def get_plot_func(plot_style, default):
        plot_style = plot_style if plot_style is not None else default
        return {'bar': sns.barplot,
                'swarm': sns.swarmplot,
                'violin': sns.violinplot}[plot_style]

    def plot_acc(data, plot_style, plot_type, listname, subjname, **kwargs):

        # set default style to bar
        plot_func = get_plot_func(plot_style, 'bar')

        if plot_type == 'list':
            ax = plot_func(data=data, x=listname, y="Accuracy", hue=listname, legend=False, **kwargs)
        elif plot_type == 'subject':
            ax = plot_func(data=data, x=subjname, y="Accuracy", **kwargs)
        elif plot_type == 'split':
            ax = plot_func(data=data, x=subjname, y="Accuracy", hue=listname, **kwargs)

        ax.set_ylabel("Accuracy", fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel(ax.get_xlabel(), fontsize=DEFAULT_LABEL_FONTSIZE)
        return ax

    def plot_temporal(data, plot_style, plot_type, listname, subjname, **kwargs):

        # set default style to bar
        plot_func = get_plot_func(plot_style, 'bar')

        if plot_type == 'list':
            ax = plot_func(data=data, x=listname, y="Temporal clustering score", hue=listname, legend=False, **kwargs)
        elif plot_type == 'subject':
            ax = plot_func(data=data, x=subjname, y="Temporal clustering score", **kwargs)
        elif plot_type == 'split':
            ax = plot_func(data=data, x=subjname, y="Temporal clustering score", hue=listname, **kwargs)

        ax.set_ylabel("Temporal clustering score", fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel(ax.get_xlabel(), fontsize=DEFAULT_LABEL_FONTSIZE)
        return ax

    def plot_fingerprint(data, plot_style, plot_type, listname, subjname, **kwargs):

        # set default style to violin
        plot_func = get_plot_func(plot_style, 'violin')

        if plot_type == 'list':
            ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=listname, legend=legend, **kwargs)
        elif plot_type == 'subject':
            ax = plot_func(data=data, x="Feature", y="Clustering Score", hue=subjname, legend=legend, **kwargs)
        else:
            ax = plot_func(data=data, x="Feature", y="Clustering Score", **kwargs)

        ax.set_ylabel("Clustering score", fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel("Feature", fontsize=DEFAULT_LABEL_FONTSIZE)
        return ax

    def plot_fingerprint_temporal(data, plot_style, plot_type, listname, subjname, **kwargs):

        # set default style to violin
        plot_func = get_plot_func(plot_style, 'violin')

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

    def plot_spc(data, plot_style, plot_type, listname, subjname, **kwargs):

        hue = subjname if plot_type == 'subject' else listname
        ax = sns.lineplot(data = data, x="Position", y="Proportion Recalled", hue=hue, **kwargs)
        ax.set_xlim(0, data['Position'].max())

        ax.set_ylabel("Proportion recalled", fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel("Position", fontsize=DEFAULT_LABEL_FONTSIZE)
        return ax

    def plot_pnr(data, plot_style, plot_type, listname, subjname, position, list_length, **kwargs):

        hue = subjname if plot_type == 'subject' else listname
        ax = sns.lineplot(data = data, x="Position", y='Probability of Recall: Position ' + str(position), hue=hue, **kwargs)
        ax.set_xlim(0,list_length-1)

        ax.set_ylabel('Probability of recall: position ' + str(position), fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel("Position", fontsize=DEFAULT_LABEL_FONTSIZE)
        return ax

    def plot_lagcrp(data, plot_style, plot_type, listname, subjname, **kwargs):

        hue = subjname if plot_type == 'subject' else listname
        y = "Conditional Response Probability"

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
        if len(lags) > 0:
            max_lag = max(abs(lags.min()), abs(lags.max()))
            if max_lag > 0:
                ax.set_xlim(-max_lag, max_lag)
        ax.set_ylabel("Conditional response probability", fontsize=DEFAULT_LABEL_FONTSIZE)
        ax.set_xlabel("Lag", fontsize=DEFAULT_LABEL_FONTSIZE)

        return ax

    # the data to plot: a subset is taken below without changing `results`
    data = results.data

    # if no grouping, set default to iterate over each list independently
    subjgroup = subjgroup if subjgroup is not None else data.index.levels[0].values
    listgroup = listgroup if listgroup is not None else data.index.levels[1].values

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
    tidy_data = format2tidy(data, subjname, listname, subjgroup, analysis=results.analysis, position=results.position)

    # Auto-suppress legend if only one group and user didn't specify
    if legend is None:
        legend = True
        if plot_type == 'list' and listname in tidy_data:
            if len(tidy_data[listname].unique()) <= 1:
                legend = False
        elif plot_type == 'subject' and subjname in tidy_data:
            if len(tidy_data[subjname].unique()) <= 1:
                legend = False

    if ax is not None:
        kwargs['ax']=ax

    # plot! The default palette applies only while drawing: the rc settings
    # (including the colour cycle) are restored afterwards
    with mpl.rc_context():
        sns.set_palette(DEFAULT_PALETTE)
        if results.analysis=='accuracy':
            ax = plot_acc(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        elif results.analysis=='temporal':
            ax = plot_temporal(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        elif results.analysis=='fingerprint':
            ax = plot_fingerprint(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        elif results.analysis=='fingerprint_temporal':
            ax = plot_fingerprint_temporal(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        elif results.analysis=='spc':
            ax = plot_spc(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        elif results.analysis=='pfr' or results.analysis=='pnr':
            ax = plot_pnr(tidy_data, plot_style, plot_type, listname, subjname, position=results.position, list_length=results.list_length,  **kwargs)
        elif results.analysis=='lagcrp':
            ax = plot_lagcrp(tidy_data, plot_style, plot_type, listname, subjname, **kwargs)
        else:
            raise ValueError("Did not recognize analysis.")

        sns.despine(ax=ax, top=True, right=True)

    # add title
    if title:
        ax.set_title(title)

    if legend is False:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    if save_path:
        with mpl.rc_context({'pdf.fonttype': 42}):
            ax.figure.savefig(save_path)

    return ax
