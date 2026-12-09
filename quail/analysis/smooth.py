"""
Smooth matching (match='smooth'): every recalled item matches every
presented item of its list, in proportion to how similar the two are.

Definition
----------
For one list with n presented items and R recalled items, smooth matching
is a matrix of weights W (R x n).  W[r, p] is the weight with which the
r-th recalled item counts as a recall of the p-th presented item:

1. For each feature f, the similarity S_f[r, p] of the recalled item's
   value to the presented item's value is computed with the similarity
   metric (see `similarity` below).
2. Negative similarities (possible for 'correlation' and 'cosine') are set
   to zero: a weight cannot be negative.
3. Several features: the clipped similarities are averaged over the
   features, S[r, p] = mean_f S_f[r, p].  A feature for which the
   similarity of a pair is not defined (the recalled item has no value for
   it, or e.g. the correlation with a constant vector) is left out of that
   pair's average.  This is what 'best' matching does with several
   features (it averages the per-feature similarities and takes the most
   similar presented item).
4. Each recalled item's weights are normalized to sum to 1 over the
   presented items of its list: W[r, p] = S[r, p] / sum_q S[r, q].  A
   recalled item whose similarities are all zero or undefined has the
   weights 0 for every presented item (its row of W is all zeros): it is
   kept in its place in the recall sequence and contributes nothing, like
   an intrusion in exact matching.

Similarity metrics (the `similarity` argument)
----------------------------------------------
'correlation'
    Pearson correlation of the two feature vectors.
'cosine'
    Cosine of the angle between the two feature vectors.
'exp'
    exp(-tau * distance), where the distance is the feature's distance
    function (the `distance` argument of quail.analyze, else
    egg.dist_funcs, else 'euclidean') and tau > 0 sets how fast the weight
    falls with distance.  As tau grows, the weights approach 'best'
    matching (all the weight on the nearest presented item).  See `tau`
    below for the default rate.
callable
    f(a, b) -> array of shape (len(a), len(b)), where a holds the feature
    values of the recalled items and b those of the presented items, one
    row per item (a column of single values for a feature with one value
    per item).
None (default)
    The similarity is derived, for each feature, from the distance in
    effect for that feature (the `distance` argument if given, else the
    egg's dist_funcs entry, else 'euclidean', as for 'best' matching): the
    'correlation' distance gives the 'correlation' similarity, the 'cosine'
    distance the 'cosine' similarity, and any other distance (a name or a
    function) gives 'exp', exp(-tau * distance).

A similarity given by name or as a function is used for all features;
`distance` then matters only for 'exp'.  Asking for 'correlation' or
'cosine' by name with a feature that is not a numeric vector raises a
ValueError.  When the correlation or cosine similarity is derived from the
distance (similarity=None) and a feature is not a numeric vector, the
similarity is undefined for that feature and it is left out.

The rate tau (the `tau` argument)
---------------------------------
tau is used only by the 'exp' similarity (given by name, or derived from
the distance when similarity is None).  A positive number is used as given,
for every list and feature.  Giving a number together with
similarity='correlation', 'cosine' or a function raises a ValueError,
because those similarities have no rate; with similarity=None it applies
to the features whose similarity is 'exp' and is not used for the others.

tau=None (default) scales the rate to the data:
tau = TAU_SCALE / m, with TAU_SCALE = 30, where m is computed separately
for each list and each feature as the median of the distances between
every recalled item and every presented item of that list that both have
a value for the feature (all recalled x presented pairs, repeats and
intrusions included; NaN or infinite distances are left out).  If m is 0
(more than half of the pairs are identical on the feature), m is the
median of the positive distances instead; if no distance is positive (all
the items are identical on the feature), every defined pair of that list
gets the similarity 1 for the feature (uniform weights: no rate could
tell the items apart).  Because tau * distance = 30 * distance / m,
multiplying a feature's distances by a constant leaves the weights
unchanged.

Why 30: the criterion is the resolution of the weights relative to the
typical distance.  With tau = 30 / m, of two presented items whose
distances from a recalled item differ by a tenth of the median, the
nearer gets exp(3), about 20 times, the weight of the farther; the
weights therefore resolve differences of about 10% of the typical
distance (which is how close the nearest and the typical item are in
many high-dimensional feature spaces) while staying spread over items
closer together than a few percent of it (a difference of 2% of m gives
a ratio of 1.8).

One-hot equivalence
-------------------
Every smooth analysis in this module is the weighted generalization of the
exact-matching analysis: when W is one-hot (each recalled item has the
weight 1 on one presented item), it gives the result of that analysis for
the recall sequence W describes.  A row of zeros acts as an intrusion.
"""
import numbers
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from ..helpers import has_item
from ..distance import feature_distances
from .. import distance as _distance

SIMILARITIES = ('correlation', 'cosine', 'exp')

# tau=None: tau = TAU_SCALE / (median distance of the list, per feature)
TAU_SCALE = 30.0

# analyses that support match='smooth'
SMOOTH_ANALYSES = ('accuracy', 'spc', 'pfr', 'pnr', 'lagcrp')


# a lag-CRP denominator at or below this is a lag that was never possible
_NEVER_POSSIBLE = 1e-12


def check_similarity(similarity=None, tau=None):
    """
    Checks the `similarity` and `tau` arguments of smooth matching

    Parameters
    ----------
    similarity : None, str or callable
        None, 'correlation', 'cosine', 'exp', or a function f(a, b) that
        returns the matrix of similarities between the rows of a and the
        rows of b

    tau : None or float
        Rate of the 'exp' similarity, exp(-tau * distance): None (scaled
        to the data, see the module docstring) or a positive, finite
        number.

    Raises
    ----------
    ValueError
        If either argument is not valid, or tau is a number and the
        similarity ('correlation', 'cosine' or a function) does not use it.
    """
    if not (similarity is None or callable(similarity)
            or (isinstance(similarity, str) and similarity in SIMILARITIES)):
        raise ValueError(
            "similarity not recognized: %r. Use 'correlation', 'cosine', "
            "'exp' (exp(-tau * distance)) or a function f(a, b) that returns "
            "the similarities between the rows of a (recalled items) and "
            "the rows of b (presented items)." % (similarity,))
    if tau is None:
        return
    if (isinstance(tau, bool) or not isinstance(tau, numbers.Real)
            or not np.isfinite(tau) or tau <= 0):
        raise ValueError('tau must be None or a positive number, got %r'
                         % (tau,))
    if similarity is not None and not (isinstance(similarity, str)
                                       and similarity == 'exp'):
        raise ValueError(
            "tau is the rate of the 'exp' similarity and is not used by "
            "similarity=%r; leave tau=None" % (similarity,))


def _scaled_rate(dist):
    """
    tau=None: the rate TAU_SCALE / m for one list and feature, where m is
    the median of the finite distances (of the positive ones if that median
    is 0).  None if no distance is positive (uniform weights).
    """
    d = dist[np.isfinite(dist)]
    m = np.median(d) if d.size else 0.0
    if m <= 0:
        d = d[d > 0]
        if d.size == 0:
            return None
        m = np.median(d)
    return TAU_SCALE / m


def _values(cells, feature):
    """
    Feature values of cells as an (items x dimensions) array, and the
    indices of the cells that have a value (the key is there and the value
    is not NaN)
    """
    keep, values = [], []
    for i, cell in enumerate(cells):
        if feature not in cell:
            continue
        value = cell[feature]
        try:
            if np.any(np.isnan(np.asarray(value, dtype=float))):
                continue
        except (TypeError, ValueError):
            pass  # text
        keep.append(i)
        values.append(value)
    if not values:
        return np.zeros((0, 0)), keep
    try:
        matrix = np.array(values)
    except ValueError:
        raise ValueError('The values of the feature %r do not all have the '
                         'same length, so they cannot be compared'
                         % (feature,)) from None
    return matrix.reshape(len(values), -1), keep


def _is_vector(matrix):
    return matrix.dtype.kind in 'biuf' and matrix.ndim == 2 and matrix.shape[1] >= 2


def _log_similarity(r, p, feature, spec, similarity, tau):
    """
    Logarithm of the clipped similarity between recalled (rows of r) and
    presented (rows of p) feature values; -inf for a similarity of zero or
    less, NaN where it is not defined
    """
    if similarity is None:
        # derived from the distance in effect for the feature
        if isinstance(spec, bytes):
            spec = spec.decode()
        if spec == 'correlation' or spec is _distance.correlation:
            similarity = 'correlation'
        elif spec == 'cosine':
            similarity = 'cosine'
        else:
            similarity = 'exp'
        if similarity != 'exp' and not (_is_vector(r) and _is_vector(p)
                                        and r.shape[1] == p.shape[1]):
            return np.full((len(r), len(p)), np.nan)
    if callable(similarity):
        sim = np.asarray(similarity(r, p), dtype=float)
        if sim.shape != (len(r), len(p)):
            raise ValueError(
                'The similarity function must return an array of shape '
                '(recalled items, presented items) = %r for the feature %r, '
                'got shape %r' % ((len(r), len(p)), feature, sim.shape))
    elif similarity == 'exp':
        from .recmat import _distances
        dist = np.asarray(_distances(r, p, spec), dtype=float)
        rate = _scaled_rate(dist) if tau is None else tau
        if rate is None:
            # all the items are identical on this feature: uniform weights
            return np.where(np.isnan(dist), np.nan, 0.0)
        return -rate * dist
    else:
        if not (_is_vector(r) and _is_vector(p)) or r.shape[1] != p.shape[1]:
            raise ValueError(
                "similarity=%r compares vectors of numbers, and the values "
                "of the feature %r are not (or not of the same length for "
                "presented and recalled items). Use similarity='exp' "
                "(exp(-tau * distance)) for this feature, or choose "
                "vector features with features=." % (similarity, feature))
        with np.errstate(divide='ignore', invalid='ignore'):
            sim = 1 - cdist(r.astype(float), p.astype(float), similarity)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(np.clip(sim, 0, None))


def list_weights(pres_cells, rec_cells, features, distances=None,
                 similarity=None, tau=None):
    """
    Smooth-matching weights of one list

    Parameters
    ----------
    pres_cells, rec_cells : lists of dicts
        The presented and the recalled items of the list (dictionaries with
        an 'item' key and feature keys), without padding

    features : list of str
        The features to compare the items on

    distances : dict or None
        feature -> distance (anything quail.distance.get_distance accepts),
        used by the 'exp' similarity and to derive the similarity when
        it is None; a feature without an entry uses 'euclidean'

    similarity : None, str or callable
        See the module docstring.

    tau : None or float
        Rate of the 'exp' similarity; None: TAU_SCALE / median distance of
        this list, per feature (see the module docstring)

    Returns
    ----------
    W : numpy array (recalled items x presented items)
        W[r, p] is the weight of presented item p for recalled item r.
        All weights are >= 0 and each row sums to 1, or to 0 for a recalled
        item that is not similar to any presented item (all similarities
        zero, negative or undefined).
    """
    check_similarity(similarity, tau)
    distances = {} if distances is None else distances
    n_rec, n_pres = len(rec_cells), len(pres_cells)
    # log of the clipped similarity per feature (the weights are computed
    # with logarithms so that exp(-tau * distance) cannot underflow to zero
    # for every presented item when tau is large)
    logs = np.full((len(features), n_rec, n_pres), np.nan)
    for f, feature in enumerate(features):
        p, p_idx = _values(pres_cells, feature)
        r, r_idx = _values(rec_cells, feature)
        if len(p_idx) == 0 or len(r_idx) == 0:
            continue
        logs[f][np.ix_(r_idx, p_idx)] = _log_similarity(
            r, p, feature, distances.get(feature, 'euclidean'), similarity, tau)
    defined = ~np.isnan(logs)
    count = defined.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        # log of the mean over the features for which the pair is defined
        log_s = (logsumexp(np.where(defined, logs, -np.inf), axis=0)
                 - np.log(count))
    log_s[count == 0] = -np.inf
    weights = np.zeros((n_rec, n_pres))
    if n_pres == 0:
        return weights
    top = log_s.max(axis=1) if n_rec else np.zeros(0)
    rows = np.isfinite(top)
    if np.any(top == np.inf):
        raise ValueError('A similarity is infinite, so the weights are not '
                         'defined')
    scaled = np.exp(log_s[rows] - top[rows, None])
    weights[rows] = scaled / scaled.sum(axis=1, keepdims=True)
    return weights


def _features_for(egg, features):
    if not features:
        first = egg.pres.values[0, 0]
        features = [k for k in (first if isinstance(first, dict) else {})
                    if k != 'item']
        if not features:
            raise ValueError('No features found.  Cannot match with best or '
                             'smooth strategy')
    if isinstance(features, (str, bytes)):
        features = [features]
    return list(features)


def smooth_weights(egg, features=None, distance=None, similarity=None,
                   tau=None):
    """
    Smooth-matching weights of every list of an egg

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    features : str, list of str or None
        Features to compare presented and recalled items on.  None: all the
        features of the egg's first presented item.

    distance : None, str, callable or dict
        Distance function(s), as for quail.analyze: None uses
        egg.dist_funcs ('euclidean' for a feature without an entry).  Used
        by the 'exp' similarity, and to derive the similarity when it is
        None.

    similarity : None, str or callable
        'correlation', 'cosine', 'exp' or a function; None derives it
        from each feature's distance: 'correlation' and 'cosine' distances
        give those similarities, any other distance gives 'exp' (see the
        module docstring).

    tau : None or float
        Rate of the 'exp' similarity, exp(-tau * distance).  None (default):
        TAU_SCALE / median distance, per list and feature (see the module
        docstring); a positive number is used as given.

    Returns
    ----------
    weights : list of numpy arrays
        One array per list (row of egg.pres), of shape (recalled items x
        presented items of that list); see `list_weights`.

    Raises
    ----------
    ValueError
        If the egg has no features, or similarity or tau is not valid.
    """
    check_similarity(similarity, tau)
    features = _features_for(egg, features)
    distances = feature_distances(getattr(egg, 'dist_funcs', None), distance)
    weights = []
    for pres_row, rec_row in zip(egg.pres.values, egg.rec.values):
        pres_cells = []
        for cell in pres_row:
            # as in recmat.list_lengths: the list ends at the first padding
            if not has_item(cell):
                break
            pres_cells.append(cell)
        rec_cells = [cell for cell in rec_row if has_item(cell)]
        weights.append(list_weights(pres_cells, rec_cells, features,
                                    distances, similarity, tau))
    return weights


def recalled_mass(W):
    """
    Expected recall of each presented item: min(1, sum over recalled items
    of W[r, p]).  The cap makes an item that was recalled twice count once,
    as in exact matching.
    """
    W = np.asarray(W, dtype=float)
    return np.minimum(1.0, W.sum(axis=0))


def smooth_spc(W, width):
    """
    Serial position curve of one list from smooth-matching weights

    spc[p] = min(1, sum_r W[r, p]) for the n presented items of the list;
    NaN for positions n..width-1 (a list shorter than the longest list).
    For one-hot W this is 1 for a recalled item and 0 otherwise.
    """
    W = np.asarray(W, dtype=float)
    result = np.full(width, np.nan)
    result[:W.shape[1]] = recalled_mass(W)
    return result


def smooth_pnr(W, position, width):
    """
    Probability of n-th recall of one list from smooth-matching weights

    pnr[p] = W[position, p] (position counted from 0), and 0 for every
    presented item if the list has no recall at that output position; NaN
    for positions past the end of a short list.  For one-hot W this is 1
    for the item recalled at that output position and 0 otherwise.
    """
    W = np.asarray(W, dtype=float)
    result = np.full(width, np.nan)
    result[:W.shape[1]] = W[position] if 0 <= position < W.shape[0] else 0.0
    return result


def smooth_lagcrp(W, width):
    """
    Lag-CRP of one list from smooth-matching weights

    Let m_r[p] = min(1, sum_{s<r} W[s, p]) be the mass of presented item p
    that was recalled before output position r ("already recalled"), and
    new_r[p] = W[r, p] * (1 - m_r[p]) the weight with which recall r is a
    first recall of item p.  For every pair of successive recalls
    (r, r + 1) and every pair of different presented items p != q:

    - the transition p -> q was made with the weight
      actual = new_r[p] * new_{r+1}[q], added to the numerator of the lag
      q - p;
    - the transition p -> q was possible with the weight
      possible = new_r[p] * sum_{q0 != p} new_{r+1}[q0] * avail(q | q0),
      added to the denominator of the lag q - p, where avail(q | q0) is 1
      if q == q0 (the item that was recalled next was available) and
      1 - m_{r+1}[q] otherwise (the part of q not yet recalled).

    The lag-CRP is numerator / denominator; a lag whose denominator is 0
    (not above 1e-12, to allow for rounding) is NaN (always so for lag 0
    and for lags of the list length or more).
    actual <= possible for every term, so the values lie in [0, 1].

    For one-hot W, m is 1 for the items recalled so far and 0 for the
    others, new_r picks out a recall that is a list item recalled for the
    first time, and the rule is the exact one: a transition counts when
    both recalls are first recalls of list items, and every item not yet
    recalled adds 1 to the denominator of its lag.

    Parameters
    ----------
    W : numpy array (recalled items x presented items)
        Smooth-matching weights of the list

    width : int
        Largest lag of the output (the padded list length)

    Returns
    ----------
    crp : numpy array of length 2 * width + 1
        Lags -width..width
    """
    W = np.asarray(W, dtype=float)
    n_rec, n = W.shape
    actual = np.zeros((n, n))    # [p, q]
    possible = np.zeros((n, n))
    # mass[r] = recalled mass of each item before output position r
    before = np.vstack([np.zeros((1, n)), np.cumsum(W, axis=0)])
    mass = np.minimum(1.0, before)
    new = W * (1 - mass[:n_rec])
    for r in range(n_rec - 1):
        a, t = new[r], new[r + 1]
        free = 1 - mass[r + 1]
        # sum over q0 != p of t[q0] * avail(q | q0), for q != p:
        #   t[q] + (sum(t) - t[p] - t[q]) * free[q]
        rest = np.clip(t.sum() - t[:, None] - t[None, :], 0, None)
        actual += np.outer(a, t)
        possible += a[:, None] * (t[None, :] + rest * free[None, :])
    crp = np.full(2 * width + 1, np.nan)
    for lag in range(-(n - 1), n):
        if lag == 0 or abs(lag) > width:
            continue
        denominator = np.trace(possible, offset=lag)
        if denominator > _NEVER_POSSIBLE:
            crp[lag + width] = np.trace(actual, offset=lag) / denominator
    return crp
