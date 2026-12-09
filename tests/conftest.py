"""Settings shared by every test"""
import os

# quail installs its optional packages (openai-whisper, sqlalchemy, h5py,
# hdf5plugin) on first use. Tests must never install anything: with this set
# (before quail is imported, and inherited by the subprocesses tests start), a
# missing package raises ImportError instead, and the tests that need the
# package are skipped.
os.environ['SNOOZY_AUTO_INSTALL'] = '0'


# small subsets of datasets hosted in contextlab/data (written by
# scripts/make_hosted_test_subsets.py; checked against the hosted data by
# tests/test_hosted_subsets.py when QUAIL_TEST_HF=1)
HOSTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'hosted')
HOSTED_NAMES = ['PolyEtal09b', 'Murd62a']


def hosted_subset(name):
    """The test subset of the hosted dataset `name` (an Egg)"""
    import quail
    return quail.load_egg(os.path.join(HOSTED, name + '.egg'))


def murdock_subset():
    """The test subset of the hosted Murdock (1962) dataset 'Murd62a': two subjects of
    each of the six conditions (lists of 10 to 40 words), in the order of the
    conditions 10-2, 15-2, 20-2, 20-1, 30-1 and 40-1 (egg.meta['condition'])"""
    return hosted_subset('Murd62a')
