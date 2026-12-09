"""The subsets of hosted datasets in tests/data/hosted (used by unit tests
without a network connection) are the first subjects of the hosted eggs.

The comparison downloads the hosted eggs and runs only when QUAIL_TEST_HF=1.
"""
import os

import pandas as pd
import pytest

import quail
from tests.conftest import HOSTED_NAMES as NAMES, hosted_subset


@pytest.mark.parametrize('name', NAMES)
def test_subset_says_where_it_comes_from(name):
    egg = hosted_subset(name)
    info = egg.meta['test_subset']
    assert info['dataset'] == name
    assert info['repository'] == quail.datasets.REPOSITORY
    assert info['sha256'] == quail.datasets.dataset_info(name)['sha256']
    assert egg.n_subjects == len(info['subjects'])
    # the per-subject meta entries are cut to the subjects of the subset
    for key in ('subjects', 'lists', 'condition', 'listgroup'):
        if egg.meta.get(key) is not None:
            assert len(egg.meta[key]) == egg.n_subjects, key


def test_murdock_subset_has_two_subjects_per_condition():
    egg = hosted_subset('Murd62a')
    assert egg.meta['condition'] == [c for c in ['ll10-2s', 'll15-2s', 'll20-2s', 'll20-1s',
                                                 'll30-1s', 'll40-1s'] for _ in range(2)]
    lengths = egg.get_pres_items().notnull().sum(axis=1).groupby(level=0).max().tolist()
    assert lengths == [10, 10, 15, 15, 20, 20, 20, 20, 30, 30, 40, 40]


@pytest.mark.skipif(os.environ.get('QUAIL_TEST_HF') != '1',
                    reason='set QUAIL_TEST_HF=1 to download the hosted data')
@pytest.mark.parametrize('name', NAMES)
def test_subset_equals_the_hosted_data(name):
    subset = hosted_subset(name)
    info = subset.meta['test_subset']
    hosted = quail.datasets.load_dataset(name, revision=info['revision'])
    hosted = hosted.crack(subjects=info['subjects'])
    assert subset.pres.index.tolist() == hosted.pres.index.tolist()
    # cells are compared as text, since an empty cell (NaN) is not equal to itself
    for cells in ['pres', 'rec']:
        a = getattr(subset, cells).values.tolist()
        b = getattr(hosted, cells).values.tolist()
        assert [[str(x) for x in row] for row in a] == [[str(x) for x in row] for row in b]
    assert subset.dist_funcs == hosted.dist_funcs
    for field in ['rec_onsets', 'rec_offsets', 'pres_onsets', 'pres_offsets']:
        ta, tb = getattr(subset, field), getattr(hosted, field)
        assert (ta is None) == (tb is None)
        if ta is not None:
            pd.testing.assert_frame_equal(ta, tb)
