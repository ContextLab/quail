"""
Write the small subsets of hosted datasets that the tests use, so that the
unit tests need no network connection:

    python scripts/make_hosted_test_subsets.py

Each file tests/data/hosted/<name>.egg holds the first subjects of the hosted
dataset <name> (quail.datasets.load_dataset(name), at quail.datasets.REVISION),
cut with quail.crack_egg and otherwise unchanged.  The meta data of the egg say
where it comes from (meta['test_subset']).  tests/test_hosted_subsets.py
checks the files against the hosted data when QUAIL_TEST_HF=1.
"""
import os

import quail
from quail import datasets

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'tests', 'data', 'hosted')

#: dataset name -> subjects kept
SUBSETS = {'PolyEtal09b': [0, 1, 2]}
SUBSETS.update({name: [0, 1] for name in [
    'Murd62a-ll10pr2', 'Murd62a-ll15pr2', 'Murd62a-ll20pr1',
    'Murd62a-ll20pr2', 'Murd62a-ll30pr1', 'Murd62a-ll40pr1']})


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, subjects in SUBSETS.items():
        egg = datasets.load_dataset(name).crack(subjects=subjects)
        egg.meta = dict(egg.meta or {})
        egg.meta['test_subset'] = {
            'dataset': name, 'repository': datasets.REPOSITORY,
            'revision': datasets.REVISION,
            'sha256': datasets.dataset_info(name)['sha256'],
            'subjects': subjects,
            'made_by': 'scripts/make_hosted_test_subsets.py'}
        path = os.path.join(OUT, name + '.egg')
        egg.save(path)
        print('wrote', path, os.path.getsize(path), 'bytes')


if __name__ == '__main__':
    main()
