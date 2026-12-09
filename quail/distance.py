#!/usr/bin/env python
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist

# the names `from quail.distance import *` gives (quail/__init__.py)
__all__ = ['match', 'correlation', 'euclidean', 'dist_funcs', 'get_distance',
           'feature_distances']

def match(a, b):
    "Returns 0 if match and 1 otherwise"
    return int(not np.array_equal(a, b))

def correlation(a, b):
    "Returns correlation distance between a and b"
    a = np.asarray(a).reshape(1, -1)
    b = np.asarray(b).reshape(1, -1)
    return float(cdist(a, b, 'correlation')[0, 0])

def euclidean(a, b):
    "Returns euclidean distance between a and b"
    return np.linalg.norm(np.subtract(a, b))

dist_funcs = {
    'match' : match,
    'correlation' : correlation,
    'euclidean' : euclidean
}


class _ScipyMetric(object):
    """
    One of scipy's named metrics as a function of two items.  `cdist_metric`
    is the name, so that code comparing many items can hand it to
    scipy.spatial.distance.cdist in a single call.
    """

    def __init__(self, name):
        self.cdist_metric = name
        self.__name__ = name

    def __call__(self, a, b):
        a = np.asarray(a, dtype=float).reshape(1, -1)
        b = np.asarray(b, dtype=float).reshape(1, -1)
        return float(cdist(a, b, self.cdist_metric)[0, 0])

    def __repr__(self):
        return 'scipy metric %r' % (self.cdist_metric,)


@lru_cache(maxsize=None)
def _is_scipy_metric(name):
    """True if scipy.spatial.distance.cdist knows a metric called `name`"""
    probe = np.array([[0., 1., 2.], [1., 3., 0.], [2., 0., 5.], [4., 1., 1.]])
    try:
        cdist(probe, probe, name)
    except ValueError as err:
        # a known metric may still reject the probe; an unknown one says so
        return 'unknown distance metric' not in str(err).lower()
    except Exception:
        return True
    return True


def get_distance(spec):
    """
    Turns the description of a distance function into the function

    This is the one place where quail resolves distance functions: the
    values of `Egg.dist_funcs` and the `distance` argument of
    `quail.analyze` all go through it.

    Parameters
    ----------
    spec : str or callable
        One of:

        - the name of one of quail's distance functions: 'match' (0 if the
          two values are equal, 1 otherwise), 'euclidean' or 'correlation'
          (see `quail.distance.dist_funcs`)
        - the name of any metric understood by
          `scipy.spatial.distance.cdist` (e.g. 'cosine', 'cityblock')
        - a callable `f(a, b)` that returns the distance between two feature
          values as a number

        A string is only ever looked up as a name: quail never evaluates
        text as code.  To use your own distance function, pass the function
        itself (it cannot be given as a string such as 'lambda a, b: ...').

    Returns
    ----------
    distance : callable
        A function `f(a, b)` giving the distance between two feature values.
        For a scipy metric name the function has an attribute `cdist_metric`
        holding that name.

    Raises
    ----------
    ValueError
        If `spec` is none of the above.  The message lists the valid names.

    Examples
    ----------
    >>> get_distance('euclidean')([0, 0], [3, 4])
    5.0
    >>> get_distance('cityblock')([0, 0], [3, 4])
    7.0
    >>> get_distance(lambda a, b: abs(a - b))(2, 5)
    3
    """
    if isinstance(spec, bytes):
        spec = spec.decode()
    if isinstance(spec, str):
        if spec in dist_funcs:
            return dist_funcs[spec]
        if _is_scipy_metric(spec):
            return _ScipyMetric(spec)
    elif callable(spec):
        return spec
    raise ValueError(
        'Distance function not recognized: %r. Use one of quail\'s distance '
        'functions (%s) or the name of a metric of '
        'scipy.spatial.distance.cdist (e.g. \'cosine\', \'cityblock\'). For '
        'any other distance, pass a callable f(a, b) that returns a number: '
        'strings are never evaluated as code.'
        % (spec, ', '.join(repr(name) for name in sorted(dist_funcs))))


def feature_distances(egg_dist_funcs, distance=None):
    """
    The distance function to use for each feature in an analysis

    Parameters
    ----------
    egg_dist_funcs : dict
        The egg's own distance functions (`Egg.dist_funcs`): feature ->
        distance (anything `get_distance` accepts)

    distance : None, str, callable or dict
        The `distance` argument of `quail.analyze`.  None: the egg's
        distance functions are used as they are.  A single distance (name or
        callable): it is used for every feature.  A
        dictionary feature -> distance: it replaces the egg's distance
        function for those features only.

    Returns
    ----------
    distances : dict
        feature -> distance.  If a single distance was given, the dictionary
        returns it for any feature, including features the egg has no
        distance function for.

    Raises
    ----------
    ValueError
        If a distance is not one that `get_distance` accepts.
    """
    base = dict(egg_dist_funcs or {})
    if distance is None:
        return base
    if isinstance(distance, dict):
        for spec in distance.values():
            get_distance(spec)
        base.update(distance)
        return base
    get_distance(distance)
    return _OneDistance(distance, base)


class _OneDistance(dict):
    """feature -> the same distance for every feature, known or not"""

    def __init__(self, spec, features):
        dict.__init__(self, {feature : spec for feature in features})
        self.spec = spec

    def __missing__(self, feature):
        return self.spec

    def get(self, feature, default=None):
        return self[feature]

    def __reduce__(self):
        return (_OneDistance, (self.spec, list(self)))
