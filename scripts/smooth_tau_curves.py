"""
Curves of match='smooth' with the default rate tau=None (tau = k / median
distance of each list, k = quail.analysis.smooth.TAU_SCALE) for several k,
next to match='best'.

Usage:
    python scripts/smooth_tau_curves.py OUT_DIR [SHERLOCK_PROCESSED_DIR]

OUT_DIR receives one PNG per dataset and distance (pfr and lag-CRP).
SHERLOCK_PROCESSED_DIR is data/processed of a clone of
ContextLab/sherlock-topic-model-paper (video_events.npy, recall_events.npy);
without it only the bundled 'naturalistic' example data are plotted.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

import quail
import quail.analysis.smooth as smooth

KS = (10, 30, 100)


def sherlock_egg(processed):
    """The Sherlock paper's events; recalled items labeled by correlation"""
    video = np.load(os.path.join(processed, 'video_events.npy'))
    # recall_events.npy is an object array of per-subject matrices
    recalls = np.load(os.path.join(processed, 'recall_events.npy'), allow_pickle=True)
    pres = [[[{'item': i, 'topics': v} for i, v in enumerate(video)]]
            for _ in range(len(recalls))]
    rec = [[[{'item': int(i), 'topics': t} for i, t in
             zip(np.argmax(1 - cdist(video, r, 'correlation'), 0), r)]]
           for r in recalls]
    return quail.Egg(pres=pres, rec=rec)


def mean_curve(egg, analysis, **kwargs):
    return egg.analyze(analysis, features=['topics'], **kwargs).data.mean()


def plot(egg, title, distance, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    curves = [('best', 'black', dict(match='best'))]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(KS)))
    curves += [('smooth, k=%g%s' % (k, ' (default)' if k == smooth.TAU_SCALE else ''),
                c, dict(match='smooth', similarity='exp', k=k)) for k, c in zip(KS, colors)]
    default_k = smooth.TAU_SCALE
    try:
        for label, color, kw in curves:
            kw = dict(kw)
            if 'k' in kw:
                smooth.TAU_SCALE = float(kw.pop('k'))
            lw = 2.5 if 'default' in label or label == 'best' else 1.3
            pfr = mean_curve(egg, 'pfr', distance=distance, **kw)
            crp = mean_curve(egg, 'lagcrp', distance=distance, **kw).loc[-10:10]
            axes[0].plot(pfr.index, pfr.values, color=color, lw=lw, label=label)
            axes[1].plot(crp.index, crp.values, 'o-', ms=3, color=color, lw=lw, label=label)
            smooth.TAU_SCALE = default_k
    finally:
        smooth.TAU_SCALE = default_k
    axes[0].set(title='pfr: %s, %s distance' % (title, distance),
                xlabel='event', ylabel='probability of first recall')
    axes[1].set(title='lag-CRP: %s, %s distance' % (title, distance),
                xlabel='lag', ylabel='conditional response probability')
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(path)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    eggs = [('naturalistic', quail.load_example_data('naturalistic'))]
    if len(sys.argv) > 2:
        eggs.insert(0, ('sherlock_paper', sherlock_egg(sys.argv[2])))
    for name, egg in eggs:
        for distance in ('euclidean', 'correlation'):
            plot(egg, name, distance,
                 os.path.join(out, 'smooth_tau_%s_%s.png' % (name, distance)))


if __name__ == '__main__':
    main()
