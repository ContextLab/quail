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
MURDOCK = ['Murd62a-ll10pr2', 'Murd62a-ll15pr2', 'Murd62a-ll20pr1',
           'Murd62a-ll20pr2', 'Murd62a-ll30pr1', 'Murd62a-ll40pr1']


def hosted_subset(name):
    """The test subset of the hosted dataset `name` (an Egg)"""
    import quail
    return quail.load_egg(os.path.join(HOSTED, name + '.egg'))


def murdock_subset():
    """The test subsets of the six Murdock (1962) conditions, stacked into one
    egg (two subjects per condition; lists of 10 to 40 words)"""
    import quail
    return quail.stack_eggs([hosted_subset(name) for name in MURDOCK])
