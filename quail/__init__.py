from importlib.metadata import version as _version

from .load import load, load_example_data, load_egg, load_fegg, loadEL, load_transcript
from .egg import Egg, FriedEgg
from .analysis.analysis import analyze
from .plot import plot
from .helpers import stack_eggs, crack_egg, recmat2egg, df2list
from .decode_speech import decode_speech
from .fingerprint import Fingerprint, OptimalPresenter
from .distance import *
from ._lazy import set_autoinstall
from . import datasets


__version__ = _version('quail')
