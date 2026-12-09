"""
Times the clustering (fingerprint) analysis and the list-reordering methods on
the 'automatic' example data (see issue #66).

Usage: python scripts/benchmark_clustering.py [repeats]

Prints the median wall-clock time of `repeats` runs (default 3) of each case.
"""
import sys
import time
import warnings

import numpy as np

import quail
from quail.fingerprint import Fingerprint, OptimalPresenter


def median_time(func, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main(repeats=3):
    warnings.simplefilter('ignore')
    egg = quail.load_example_data('automatic')
    three = egg.crack(subjects=[0, 1, 2])
    subject = egg.crack(subjects=[0])
    one_list = egg.crack(subjects=[0], lists=[0])
    presenter = OptimalPresenter(strategy='stabilize',
                                 fingerprint=Fingerprint(init=subject))

    def permuted(parallel):
        np.random.seed(1)
        three.analyze('fingerprint', permute=True, n_perms=200, parallel=parallel)

    def order(method, nperms):
        np.random.seed(2)
        presenter.order(one_list, method=method, nperms=nperms, parallel=False)

    permuted(True)      # start the worker processes before timing them
    cases = [
        ('fingerprint, 30 subjects, no permutations', lambda: egg.analyze('fingerprint')),
        ('fingerprint, 3 subjects, 200 permutations, serial', lambda: permuted(False)),
        ('fingerprint, 3 subjects, 200 permutations, parallel', lambda: permuted(True)),
        ('order: permute, 2500 candidates', lambda: order('permute', 2500)),
        ('order: stick', lambda: order('stick', 1)),
        ('order: best_stick, 200 candidates', lambda: order('best_stick', 200)),
        ('order: best_choice, 20 candidates', lambda: order('best_choice', 20)),
    ]
    for name, func in cases:
        print('%-55s %8.4f s' % (name, median_time(func, repeats)))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
