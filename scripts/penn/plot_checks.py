"""Draws the serial position curve and the lag-CRP of converted eggs with
quail.plot, for checking the conversion by eye.

    python scripts/penn/plot_checks.py --eggs <dir> --out <png> [--only NAME ...] [--by KEY]

--by KEY splits the lists by a list-level field of meta['lists'] (for example
`condition`), using a per-subject listgroup.
"""
import argparse
import glob
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import quail  # noqa: E402


def listgroup(egg, by):
    if by is None:
        return ['all lists'] * egg.n_lists
    groups = []
    for lists in egg.meta['lists']:
        labels = [str(l[by]) for l in lists]
        groups.append(labels + ['(no list)'] * (egg.n_lists - len(labels)))
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--eggs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--by')
    args = ap.parse_args(argv)
    warnings.simplefilter('ignore')
    names = args.only or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.eggs, '*.egg')))
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 3.2 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        egg = quail.load_egg(os.path.join(args.eggs, name + '.egg'))
        group = listgroup(egg, args.by)
        for ax, analysis in zip(row, ['spc', 'lagcrp']):
            fried = egg.analyze(analysis, listgroup=group)
            quail.plot(fried, ax=ax, show=False,
                       title='%s: %s' % (name, analysis), legend=args.by is not None)
    fig.tight_layout()
    fig.savefig(args.out, dpi=70)


if __name__ == '__main__':
    main()
