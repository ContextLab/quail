"""
Make the figures of the README (docs/_static/plot_*.png) with the code of the
README, from the hosted dataset PolyEtal09b (downloaded with quail.datasets):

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


if __name__ == '__main__':
    main()
