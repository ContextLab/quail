import numpy as np
from scipy.spatial.distance import cdist
from ..distance import get_distance, feature_distances
from ..helpers import nanmean, has_item


def vector_features(egg):
    """
    Names of the egg's features whose values are vectors (more than one
    number per item), judged from the first presented item, e.g. ['topics']
    for the naturalistic example data
    """
    first = egg.pres.values[0, 0]
    if not isinstance(first, dict):
        return []
    return [key for key, value in first.items()
            if key != 'item' and np.ndim(value) == 1 and np.size(value) > 1]


def _similarities(pres_cells, rec_cells, feature, spec):
    """
    Similarity (1 - distance) of every presented item (rows) to every
    recalled item (columns) of one list along one feature; None if the list
    has no presented or no recalled item with that feature
    """
    p = [cell[feature] for cell in pres_cells if has_item(cell) and feature in cell]
    r = [cell[feature] for cell in rec_cells if has_item(cell) and feature in cell]
    if len(p) == 0 or len(r) == 0:
        return None
    p = np.array(p, dtype=float).reshape(len(p), -1)
    r = np.array(r, dtype=float).reshape(len(r), -1)
    metric = get_distance(spec)
    if isinstance(spec, str) and (spec in ('euclidean', 'correlation')
                                  or hasattr(metric, 'cdist_metric')):
        return 1 - cdist(p, r, spec)
    from .clustering import _pairwise_distances
    return 1 - _pairwise_distances(p, r, metric)


def _precision(sim, is_correlation):
    """
    Mean over recalled items of the similarity to the best-matching
    presented item.  Correlations are averaged after Fisher's z
    transformation, as in the reference code.
    """
    best = np.max(sim, axis=0)
    if not is_correlation:
        return float(nanmean(best))
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(np.tanh(nanmean(np.arctanh(best))))


def _distinctiveness(sim, is_correlation=None):
    """
    Mean over recalled items of the largest z-scored similarity: each
    recalled item's similarities to all presented items are z-scored
    (population standard deviation), and the largest is how much its best
    match stands out from its match to everything else.
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        z = (sim - sim.mean(axis=0)) / sim.std(axis=0)
    return float(nanmean(z.max(axis=0)))


def _check_feature(egg, feature, spec):
    """
    Raises a ValueError if the precision and distinctiveness analyses cannot
    be computed along a feature: its values are text, or they are single
    numbers and the distance is the correlation distance (the correlation of
    two single numbers is not defined, so every score would be NaN).  Judged
    from the first presented item that has the feature; a feature that no
    presented item has is left alone (its scores are NaN).
    """
    value = next((cell[feature] for cell in egg.pres.values.ravel()
                  if has_item(cell) and feature in cell), None)
    if value is None:
        return
    if isinstance(value, (str, bytes)) or np.asarray(value).dtype.kind in 'USO':
        raise ValueError(
            'The precision and distinctiveness analyses cannot use the '
            'feature %r: its values are text (e.g. %r), and these analyses '
            'compare vectors of numbers (e.g. topic vectors). Choose a '
            'vector feature with features=.' % (feature, value))
    if np.size(value) < 2 and isinstance(spec, str) and spec == 'correlation':
        raise ValueError(
            'The precision and distinctiveness analyses cannot use the '
            'feature %r with the correlation distance: its values are '
            'single numbers (e.g. %r), and a correlation needs vectors, so '
            'every score would be NaN. Choose a vector feature with '
            'features=, or pass another distance (e.g. '
            "distance='euclidean')." % (feature, value))


def _no_smooth(match):
    if match == 'smooth':
        raise ValueError("match='smooth' is not defined for the precision "
                         "and distinctiveness analyses. Use match='exact'.")


def _naturalistic_helper(egg, score, distance, features):
    if features is None:
        features = vector_features(egg)
    elif isinstance(features, (str, bytes)):
        features = [features]
    if len(features) == 0:
        raise ValueError('The precision and distinctiveness analyses need a '
                         'feature whose values are vectors (e.g. topic '
                         'vectors); this egg has none')
    if distance is None:
        distance = 'correlation'
    distances = feature_distances(getattr(egg, 'dist_funcs', None), distance)
    for feature in features:
        _check_feature(egg, feature, distances.get(feature, 'correlation'))
    result = np.full((egg.pres.shape[0], len(features)), np.nan)
    for row, (pres_cells, rec_cells) in enumerate(zip(egg.pres.values, egg.rec.values)):
        for col, feature in enumerate(features):
            spec = distances.get(feature, 'correlation')
            sim = _similarities(pres_cells, rec_cells, feature, spec)
            if sim is not None:
                result[row, col] = score(sim, isinstance(spec, str) and spec == 'correlation')
    return nanmean(result, axis=0)


def precision_helper(egg, match='exact', distance=None, features=None):
    """
    Precision of recall: how closely each recalled item matches the
    presented item it resembles most

    Defined as in Heusser, Fitzpatrick & Manning (2021, Nature Human
    Behaviour).  For one list, every recalled item (recall event) is
    compared with every presented item (e.g. episode event) along a vector
    feature; the precision is the average, over recalled items, of the
    highest similarity (1 - distance) to any presented item.  With the
    correlation distance (the default) the similarities are correlations
    and are averaged after Fisher's z transformation, as in the paper's
    code (a perfect correlation of 1 then gives a precision of 1).  With
    any other distance the plain mean is used.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze.  Presented and recalled items must carry the
        feature (e.g. quail.load_example_data('naturalistic'), feature
        'topics').

    match : str
        Not used (accepted for consistency with the other analyses), except
        that 'smooth' raises a ValueError: smooth matching is not defined
        for this analysis.

    distance : None, str, callable or dict
        None (default): correlation distance for every feature.  A single
        distance (see quail.distance.get_distance): used for every feature.
        A dictionary feature -> distance: those features use it and the
        others the egg's own distance function (egg.dist_funcs).

    features : str or list of str
        Feature(s) to use.  Default (None): the features whose values are
        vectors.  A feature whose values are text, or single numbers
        compared with the correlation distance, raises a ValueError (the
        same holds for the distinctiveness analysis).

    Returns
    ----------
    precision : numpy array
        One value per feature, averaged over the lists of the egg; NaN for
        a list without recalled items that carry the feature.
    """
    _no_smooth(match)
    return _naturalistic_helper(egg, _precision, distance, features)


def distinctiveness_helper(egg, match='exact', distance=None, features=None):
    """
    Distinctiveness of recall: how much each recalled item's best match
    stands out from its match to the other presented items

    Defined as in the code of Heusser, Fitzpatrick & Manning (2021, Nature
    Human Behaviour).  For one list, the similarities (1 - distance) of a
    recalled item to all presented items are z-scored; the largest z-score
    is that recalled item's distinctiveness, and the list's distinctiveness
    is the mean over recalled items.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze.  Presented and recalled items must carry the
        feature.

    match : str
        Not used (accepted for consistency with the other analyses), except
        that 'smooth' raises a ValueError: smooth matching is not defined
        for this analysis.

    distance : None, str, callable or dict
        As for the precision analysis: correlation distance by default.

    features : str or list of str
        Feature(s) to use.  Default (None): the features whose values are
        vectors.

    Returns
    ----------
    distinctiveness : numpy array
        One value per feature, averaged over the lists of the egg; NaN for
        a list without recalled items that carry the feature.
    """
    _no_smooth(match)
    return _naturalistic_helper(egg, _distinctiveness, distance, features)
