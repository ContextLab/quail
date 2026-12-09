"""
Write the small subsets of hosted datasets that the tests use, so that the
unit tests need no network connection:

    python scripts/make_hosted_test_subsets.py [--local <folder>]

Each file tests/data/hosted/<name>.egg holds some subjects of the hosted
dataset <name> (quail.datasets.load_dataset(name), at quail.datasets.REVISION),
cut with quail.crack_egg and otherwise unchanged (date_created included), except that the per-subject
entries of the meta data (meta['subjects'], meta['lists'], meta['condition'],
meta['listgroup'], ...) are cut to the same subjects.  The meta data of the egg
say where it comes from (meta['test_subset']).  tests/test_hosted_subsets.py
checks the files against the hosted data when QUAIL_TEST_HF=1.

--local <folder> reads the eggs from a local build of the repository
(<folder>/behavioral/<name>.egg, made by scripts/build_hf_dataset.py) instead of
downloading them, for example before the build is uploaded.  The files must
match the checksums of the manifest shipped with quail
(quail/data/datasets_index.json), as downloaded files must.
"""
import argparse
import hashlib
import os

import quail
from quail import datasets

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   'tests', 'data', 'hosted')


def first_of_each_condition(n):
    """The first n subjects of every condition (meta['condition'])"""
    def pick(egg):
        conditions = egg.meta['condition']
        return [i for i, c in enumerate(conditions) if conditions[:i].count(c) < n]
    return pick


#: dataset name -> subjects kept (a list, or a function of the egg)
SUBSETS = {'PolyEtal09b': [0, 1, 2],
           # two subjects of each of the six conditions (lists of 10 to 40 words)
           'Murd62a': first_of_each_condition(2)}

#: meta entries with one value per subject
PER_SUBJECT = ('subjects', 'lists', 'condition', 'listgroup', 'n_lists_per_subject', 'fsiq')


def load(name, local=None):
    """The hosted egg `name`, downloaded or (local) read from a local build; either way
    checked against the sha256 of the manifest shipped with quail."""
    if local is None:
        return datasets.load_dataset(name)
    folder, filename, digest = datasets._checked_entry(name)
    path = os.path.join(local, folder, filename)
    with open(path, 'rb') as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != digest:
        raise IOError('%s: sha256 %s, the manifest shipped with quail says %s'
                      % (path, got, digest))
    return quail.load_egg(path)


def subset(egg, subjects):
    """The subjects of egg, with the per-subject meta entries cut to them"""
    part = egg.crack(subjects=subjects)
    meta = dict(egg.meta or {})
    for key in PER_SUBJECT:
        value = meta.get(key)
        if isinstance(value, list) and len(value) == egg.n_subjects:
            meta[key] = [value[i] for i in subjects]
    if isinstance(meta.get('listgroup'), list):
        meta['listgroup'] = [row[:part.n_lists] for row in meta['listgroup']]
    if 'n_subjects' in meta:
        meta['n_subjects'] = len(subjects)
    part.meta = meta
    # the date of the source egg, not of this run, so that the file depends only on
    # the source egg (crack_egg stamps the current time)
    part.date_created = egg.date_created
    return part


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument('--local', help='folder of a local build of the repository (read instead '
                                    'of downloading)')
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    for name, subjects in SUBSETS.items():
        egg = load(name, args.local)
        if callable(subjects):
            subjects = subjects(egg)
        part = subset(egg, subjects)
        part.meta['test_subset'] = {
            'dataset': name, 'repository': datasets.REPOSITORY,
            'revision': datasets.REVISION,
            'sha256': datasets.dataset_info(name)['sha256'],
            'subjects': subjects,
            'made_by': 'scripts/make_hosted_test_subsets.py'}
        path = os.path.join(OUT, name + '.egg')
        part.save(path)
        print('wrote', path, os.path.getsize(path), 'bytes')


if __name__ == '__main__':
    main()
