"""Settings shared by every test"""
import os

# quail installs its optional packages (openai-whisper, sqlalchemy, h5py,
# hdf5plugin) on first use. Tests must never install anything: with this set
# (before quail is imported, and inherited by the subprocesses tests start), a
# missing package raises ImportError instead, and the tests that need the
# package are skipped.
os.environ['SNOOZY_AUTO_INSTALL'] = '0'
