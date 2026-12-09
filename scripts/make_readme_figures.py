"""
Make the figures of the README (docs/_static/plot_*.png) with the code of the
README, from the hosted dataset PolyEtal09b, and the banner of the documentation
(docs/_static/murdock_1962_analysis.png) with the code of the Murdock (1962)
tutorial, from the six hosted Murdock datasets (downloaded with quail.datasets):

    python scripts/make_readme_figures.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import quail  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'docs', '_static')

# analysis, title, file name, other arguments of analyze
FIGURES = [
    ('accuracy', 'Recall Accuracy', 'plot_acc', {}),
    ('spc', 'Serial Position Curve', 'plot_spc', {}),
    ('pfr', 'Probability of First Recall', 'plot_pfr', {}),
    ('lagcrp', 'Lag-CRP', 'plot_lagcrp', {}),
    ('fingerprint', 'Memory Fingerprint', 'plot_fingerprint', {'features': ['task', 'temporal']}),
]


def main():
    egg = quail.datasets.load_dataset('PolyEtal09b')
    listgroup = ['average'] * egg.n_lists
    for analysis, title, name, kwargs in FIGURES:
        egg.analyze(analysis, listgroup=listgroup, **kwargs).plot(title=title, show=False)
        path = os.path.join(OUT, name + '.png')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close('all')
        print('wrote', path)

    banner()


MURDOCK = {'LL10-2s': 'Murd62a-ll10pr2', 'LL15-2s': 'Murd62a-ll15pr2',
           'LL20-1s': 'Murd62a-ll20pr1', 'LL20-2s': 'Murd62a-ll20pr2',
           'LL30-1s': 'Murd62a-ll30pr1', 'LL40-1s': 'Murd62a-ll40pr1'}


def banner():
    """The PFR, lag-CRP and SPC figure of docs/tutorial/murdock_1962.ipynb."""
    eggs = {condition: quail.datasets.load_dataset(name) for condition, name in MURDOCK.items()}
    egg = quail.stack_eggs(list(eggs.values()))
    subjgroup = [condition for condition, e in eggs.items() for _ in range(e.n_subjects)]
    listgroup = ['average'] * egg.n_lists

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), layout='constrained')
    for ax, analysis in zip(axes, ['pfr', 'lagcrp', 'spc']):
        egg.analyze(analysis, listgroup=listgroup).plot(
            ax=ax, subjgroup=subjgroup, plot_type='subject', legend=analysis == 'pfr', show=False)
    for ax, title, xlabel, ylabel in zip(
            axes, ['Probability of First Recall', 'Lag-CRP', 'Serial Position Curve'],
            ['Serial Position', 'Lag', 'Serial Position'],
            ['Probability', 'Conditional probability', 'Recall Probability']):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    axes[0].set_ylim([0, 0.6])
    axes[1].set_xlim([-10, 10])
    axes[1].axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    axes[2].set_ylim([0, 1])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, labels, title='Subject Group', loc='outside right upper')
    fig.suptitle('Murdock (1962) Free Recall Data', fontsize=14)
    path = os.path.join(OUT, 'murdock_1962_analysis.png')
    fig.savefig(path, dpi=150)
    plt.close('all')
    print('wrote', path)


if __name__ == '__main__':
    main()
