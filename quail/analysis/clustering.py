import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from ..distance import dist_funcs as distdict
from .. import distance as _distance
from ..distance import get_distance, feature_distances
from ..helpers import nanmean, match_presented


def fingerprint_helper(egg, permute=False, n_perms=1000,
                       match='exact', distance=None, features=None,
                       parallel=False, n_jobs=-1, random_state=None):
    """
    Computes clustering along a set of feature dimensions

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    permute : bool
        Determines whether to correct clustering scores by shuffling recall order
        to create a distribution of clustering scores. Default is False.

    n_perms : int
        Number of permutations to run for "corrected" clustering scores.
        Default is 1000.

    match : str (exact, best)
        How recalled items are mapped onto presented items.  'smooth'
        matching is not defined for the clustering scores (they rank the
        distance of each transition among the possible ones, which needs
        one presented item per recalled item) and raises a ValueError.  If exact
        (default), a recalled item is the presented item with the same 'item'
        value; a recalled item that was not presented is an intrusion, and
        the transitions into and out of it are not scored. If best,
        each recalled item is mapped, separately for every feature, to the
        presented item whose value of that feature is closest (using the
        egg's distance function for that feature), so recalled items need
        that feature; a recalled item without a value for the feature (the
        key is missing, or the value is NaN) is left out of the sequence
        for that feature.  For the 'temporal' feature this means: recalled
        items that were given as bare items get the serial position of the
        presented item with the same 'item' value when the egg is made, so
        'best' matching then follows the exactly matched recalls and leaves
        out the intrusions.  If the recalled items carry their own
        'temporal' values (e.g. their position in the recall sequence),
        those are matched to the nearest serial position, which says
        nothing about recall order: use match='exact' for temporal
        clustering unless the values are estimates of serial position.

    distance : None, str, callable or dict
        The distance function of each feature.  None (default): every
        feature is compared with the egg's own distance function for it
        (egg.dist_funcs).  A single distance (anything
        quail.distance.get_distance accepts): used for all features.  A
        dictionary feature -> distance: replaces the egg's distance function
        for those features only.

    features : str or list
        Feature, or list of features, to analyze. If None, uses all
        available features.

    parallel : bool
        If True, the lists are analyzed in parallel with joblib. Default is
        False (serial). The result does not depend on this setting.

    n_jobs : int
        Number of parallel jobs. Default is -1 (use all cores).
        Only used if parallel=True.

    random_state : int or None
        Seed for the permutations (permute=True). If None (default), seeds
        are drawn from numpy's global random state, so np.random.seed makes
        the result reproducible.

    Returns
    ----------
    probabilities : Numpy array
      Each number represents clustering along a different feature dimension
    """

    if features is None:
        features = list(egg.dist_funcs.keys())
    elif isinstance(features, (str, bytes)):
        features = [features]
    else:
        features = list(features)

    if match not in ('exact', 'best'):
        raise ValueError("Fingerprint and temporal analyses support match='exact' "
                         "or match='best', got %r" % (match,))

    rows = [(_valid_cells(egg.pres.loc[idx].values),
             _valid_cells(egg.rec.loc[idx].values))
            for idx in egg.pres.index.tolist()]

    # one seed per list, drawn up front, so that the result is the same
    # whether or not the lists are analyzed in parallel
    if permute:
        rng = np.random if random_state is None else np.random.RandomState(random_state)
        seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=len(rows))]
    else:
        seeds = [None] * len(rows)

    dist_funcs = feature_distances(egg.dist_funcs, distance)

    args = [(pres, rec, features, dist_funcs, distdict, permute, n_perms,
             match, seed) for (pres, rec), seed in zip(rows, seeds)]

    if parallel and len(rows) > 1:
        weights = Parallel(n_jobs=n_jobs)(delayed(_list_weights)(*a) for a in args)
    else:
        weights = [_list_weights(*a) for a in args]

    return nanmean(np.array(weights, dtype=float).reshape(len(rows), len(features)), axis=0)


def _valid_cells(cells):
    """Cells of one row of egg.pres or egg.rec that hold an item (not padding)"""
    return [cell for cell in cells
            if cell and not (isinstance(cell.get('item'), float) and np.isnan(cell.get('item', 0)))]


def _get_corrected_rank(x, dists):
    # Not used by the analyses (see _transition_score for the score they use).
    # Legacy behavior: Average rank of matches (unnormalized? No, normalized by len)
    # dists are sorted ascending by default in numpy, but we assumed descending for 'rank'?
    # Fingerprint logic: High rank = Good match (low distance).
    # If dists=[1, 0, 0, 0] and x=0.
    # Descending: [1, 0, 0, 0]. 0 matches at indices 1, 2, 3.
    # 1-based ranks: 2, 3, 4. Avg: 3.
    # Score: 3 / 4 = 0.75.

    # Implementation:
    # Sort dists descending
    dists_sorted = np.sort(dists)[::-1]
    # Find indices where equal
    matches = np.where(dists_sorted == x)[0]
    if len(matches) == 0:
        return np.nan # Should not happen if x is in dists?

    # 1-based ranks
    ranks = matches + 1
    avg_rank = np.mean(ranks)
    return avg_rank / len(dists)


def _get_weights(slices, features, distdict, permute, n_perms, match, distance):
    """Clustering scores (slices x features) for a list of single-list eggs"""
    weights = np.zeros((len(slices), len(features)))
    for sdx, s in enumerate(slices):
        seed = int(np.random.randint(0, 2**31 - 1)) if permute else None
        weights[sdx, :] = _list_weights(_valid_cells(s.pres.values[0]),
                                        _valid_cells(s.rec.values[0]),
                                        features, s.dist_funcs, distdict,
                                        permute, n_perms, match, seed)
    return weights


def _list_weights(pres_cells, rec_cells, features, dist_funcs, distdict_module,
                  permute, n_perms, match, seed=None):
    """
    Clustering score of one list for each feature.

    pres_cells, rec_cells : the list's presented and recalled cells (dicts
        with an 'item' key and feature keys), without padding

    A list needs two recalls to have a transition; a list without a scoreable
    transition (see _clustering_score) gets NaN.
    """
    if len(rec_cells) < 2:
        return np.full(len(features), np.nan)

    rng = np.random.RandomState(seed) if permute else None
    weights = np.full(len(features), np.nan)

    for fdx, feature in enumerate(features):
        cells = [cell for cell in pres_cells if feature in cell]
        if len(cells) == 0:
            continue
        metric = _metric(dist_funcs, feature, distdict_module)
        p = _feature_matrix(cells, feature)
        distmat = _pairwise_distances(p, p, metric)

        if match == 'exact':
            r_idxs = _match_exact([cell['item'] for cell in cells],
                                  [cell['item'] for cell in rec_cells])
        else:
            r_idxs = _match_best(p, [cell for cell in rec_cells if feature in cell],
                                 feature, metric)

        real = _clustering_score(distmat, r_idxs)
        if not permute or np.isnan(real):
            weights[fdx] = real
            continue

        # proportion of shuffled recall orders that score lower than the
        # observed order; equal scores count one half
        # (the shuffles are drawn one at a time, in order, so that a seed
        # gives the same shuffles as scoring them one by one would)
        r_arr = np.asarray(r_idxs, dtype=int)
        if n_perms > 0:
            orders = np.array([rng.permutation(r_arr) for _ in range(n_perms)])
            perms = _clustering_scores(distmat, orders)
        else:
            perms = np.zeros(0)
        perms = perms[~np.isnan(perms)]
        if len(perms) > 0:
            weights[fdx] = (np.sum(perms < real) + 0.5 * np.sum(perms == real)) / len(perms)

    return weights


def _metric(dist_funcs, feature, distdict_module):
    """The distance function of a feature, from its entry in dist_funcs"""
    try:
        spec = dist_funcs[feature]
    except KeyError:
        raise ValueError('No distance function for feature %r: add it to '
                         'egg.dist_funcs or pass distance=' % (feature,)) from None
    if isinstance(spec, str) and spec in distdict_module:
        return distdict_module[spec]
    return get_distance(spec)


def _feature_matrix(cells, feature):
    """Feature values of cells as an (items x dimensions) array"""
    f = np.array([cell[feature] for cell in cells])
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    return f


def _pairwise_distances(a, b, metric):
    """
    Distances between the rows of a and the rows of b (a rows x b rows), equal
    to scipy.spatial.distance.cdist(a, b, metric).

    For quail's own distance functions (quail.distance.match, euclidean and
    correlation) the matrix is computed without one Python call per pair of
    items. The arithmetic is the same as that of the functions themselves, so
    the result is the same to the last bit (clustering scores are ranks of
    distances, so they depend on which distances are exactly equal). Any
    other metric, and any input these shortcuts do not cover, goes through
    cdist.
    """
    try:
        if metric is _distance.match:
            fast = _match_distances(a, b)
        elif metric is _distance.euclidean:
            fast = _euclidean_distances(a, b)
        elif metric is _distance.correlation:
            fast = _correlation_distances(a, b)
        else:
            fast = None
    except Exception:
        fast = None
    if fast is None:
        # a scipy metric resolved by quail.distance.get_distance
        metric = getattr(metric, 'cdist_metric', metric)
        if (callable(metric) and metric not in _QUAIL_METRICS and a.ndim == 2
                and b.ndim == 2 and a.shape[1] == 1 and b.shape[1] == 1):
            # a user's function of two feature values: for a feature with
            # one value per item it gets the two values, not arrays of one
            return np.array([[float(np.squeeze(metric(x, y))) for y in b[:, 0]]
                             for x in a[:, 0]], dtype=float).reshape(len(a), len(b))
        return cdist(a, b, metric)
    return fast


_QUAIL_METRICS = (_distance.match, _distance.euclidean, _distance.correlation)


def _same_width(a, b):
    return a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[1] and a.shape[1] > 0


def _match_distances(a, b):
    """quail.distance.match for every pair of rows: 0 if equal, 1 otherwise"""
    if not _same_width(a, b) or a.dtype.kind not in 'biufUS' or b.dtype.kind not in 'biufUS':
        return None
    if (a.dtype.kind in 'US') != (b.dtype.kind in 'US'):
        return None
    return (a[:, None, :] != b[None, :, :]).any(axis=2).astype(float)


def _euclidean_distances(a, b):
    """
    quail.distance.euclidean for every pair of rows.

    cdist converts its input to double for a function called 'euclidean',
    and the function returns sqrt(d.dot(d)) for the difference d of two
    rows. With one column that is sqrt(d * d), computed here for all pairs at
    once. With several columns the same dot product is taken pair by pair (a
    vectorized sum could add the squares in another order and differ in the
    last bit); when a and b are the same matrix only half of the pairs are
    computed, because d.dot(d) is the same for d and -d.
    """
    if not _same_width(a, b) or a.dtype.kind not in 'biuf' or b.dtype.kind not in 'biuf':
        return None
    same = a is b
    a = np.ascontiguousarray(a, dtype=np.double)
    b = a if same else np.ascontiguousarray(b, dtype=np.double)
    if a.shape[1] == 1:
        d = a - b.T
        return np.sqrt(d * d)
    sq = np.empty((a.shape[0], b.shape[0]))
    if same:
        for i in range(a.shape[0]):
            d = a[i] - a[i:]
            sq[i, i:] = [row.dot(row) for row in d]
            sq[i:, i] = sq[i, i:]
    else:
        for i in range(a.shape[0]):
            d = a[i] - b
            sq[i] = [row.dot(row) for row in d]
    return np.sqrt(sq)


def _correlation_distances(a, b):
    """
    quail.distance.correlation for every pair of rows. The function calls
    cdist(..., 'correlation') on one pair of rows; scipy computes each pair
    independently of the others, so one call for all pairs gives the same
    values.
    """
    if not _same_width(a, b) or a.dtype.kind not in 'biuf' or b.dtype.kind not in 'biuf':
        return None
    return cdist(a, b, 'correlation')


INTRUSION = -1


def _match_exact(pres_items, rec_items):
    """
    Index of the presented item for each recalled item, in order of recall;
    INTRUSION (-1) for a recalled item that was not presented.  The k-th
    recall of an item that was presented more than once is its k-th
    presentation (see quail.helpers.match_presented).
    """
    return match_presented(pres_items, rec_items)


def _match_best(p, rec_cells, feature, metric):
    """Index of the closest presented item (rows of p) for each recalled item"""
    if len(rec_cells) == 0:
        return []
    r = _feature_matrix(rec_cells, feature)
    matchmat = _pairwise_distances(r, p, metric)  # recalls x presented items
    usable = ~np.isnan(matchmat).all(axis=1)
    return [int(np.nanargmin(row)) for row in matchmat[usable]]


def _transition_score(n_greater, n_equal, n):
    """
    Clustering score of one transition (numbers or arrays of the same shape):
    the percentile rank of the distance of the item recalled next among the
    distances to the candidates.

    n_greater : number of candidates farther from the current item than the
        item recalled next
    n_equal : number of candidates at the same distance as the item recalled
        next, that item included (so at least 1)
    n : number of candidates (the items not recalled yet, the one recalled
        next included)

    The score is

        (n_greater + (n_equal - 1) / 2) / (n - 1)

    the proportion of the other candidates that are farther from the current
    item than the item recalled next, ties counting one half: 1 if the
    closest candidate was recalled next, 0 if the farthest was, and exactly
    0.5 when every candidate is tied (as for a feature that has the same value
    for every item). With a single candidate (n = 1) there is no choice to
    score and the score is NaN; such transitions are left out of the average.

    This is the temporal and semantic factor score of Polyn, Norman & Kahana
    (2009, Psychological Review 116(1), 129-156; PMC2630591): the proportion
    of the possible distances (to the words not yet recalled) that the
    observed distance is less than, ties counting halfway, so that the
    closest choice scores 1. It equals 1 - percentile_rank in psifr
    (github.com/mortonne/psifr, src/psifr/stats.py, as used by rank_lags and
    rank_distance), where percentile_rank = (rank - 1) / (n - 1) with
    average ranks and is NaN when one candidate remains.
    """
    n_greater = np.asarray(n_greater, dtype=float)
    n_equal = np.asarray(n_equal, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        score = (n_greater + (n_equal - 1) / 2.0) / (n - 1)
    return np.where(n > 1, score, np.nan)


def _clustering_score(distmat, r_idxs):
    """
    Mean clustering score over the transitions of one recall sequence.

    distmat : presented items x presented items distances along one feature
    r_idxs : indices of the presented items, in order of recall; a negative
        index (INTRUSION) marks a recalled item that was not presented

    For each transition (current -> next), the candidates are the presented
    items that have not been recalled yet (without the current item). The
    score is the rank of the next item among the candidates by closeness to
    the current item, as a percentile rank (see _transition_score): 1 if the
    closest candidate was recalled next, 0 if the farthest was, 0.5 when all
    the candidates are tied. A transition with a single candidate left has no
    score and is left out of the average. A transition is scored only
    if both of its items are presented items recalled for the first time:
    transitions into or out of an intrusion or a repeated recall are skipped
    (as in the lag-CRP analysis), not bridged. Intrusions do not change the
    candidates. Returns NaN if no transition can be scored.
    """
    seen = np.zeros(distmat.shape[0], dtype=bool)
    ranks = []
    for i in range(len(r_idxs) - 1):
        c_idx, n_idx = r_idxs[i], r_idxs[i + 1]
        if c_idx < 0:
            continue
        c_is_new = not seen[c_idx]
        seen[c_idx] = True
        # seen[n_idx] also covers an immediate repeat (n_idx == c_idx)
        if not c_is_new or n_idx < 0 or seen[n_idx]:
            continue
        dists = distmat[c_idx]
        target_dist = dists[n_idx]
        dists_filt = dists[~seen]
        n_greater = np.sum(dists_filt > target_dist)
        n_equal = np.sum(dists_filt == target_dist)
        if len(dists_filt) < 2:
            continue   # a single candidate: no choice to score
        ranks.append(float(_transition_score(n_greater, n_equal, len(dists_filt))))
    if len(ranks) == 0:
        return np.nan
    return float(np.mean(ranks))


def _clustering_scores(distmat, orders):
    """
    _clustering_score of each row of orders (recall sequences x recalls), as
    an array. Gives exactly the values of calling _clustering_score on one
    row at a time, but works on all the sequences at once: this is what makes
    the permutation correction fast.
    """
    orders = np.asarray(orders)
    n_seqs, n_recalls = orders.shape
    if n_recalls < 2 or n_seqs == 0:
        return np.full(n_seqs, np.nan)

    rows = np.arange(n_seqs)
    seen = np.zeros((n_seqs, distmat.shape[0]), dtype=bool)
    ranks = np.zeros((n_seqs, n_recalls - 1))
    scored = np.zeros((n_seqs, n_recalls - 1), dtype=bool)
    presented = orders >= 0
    safe = np.where(presented, orders, 0)   # intrusions point at item 0, unused

    for i in range(n_recalls - 1):
        c_idx, n_idx = safe[:, i], safe[:, i + 1]
        c_ok = presented[:, i]
        c_is_new = c_ok & ~seen[rows, c_idx]
        seen[rows[c_ok], c_idx[c_ok]] = True
        ok = c_is_new & presented[:, i + 1] & ~seen[rows, n_idx]
        if not ok.any():
            continue
        dists = distmat[c_idx]
        target = dists[rows, n_idx][:, None]
        left = ~seen
        n_greater = ((dists > target) & left).sum(axis=1)
        n_equal = ((dists == target) & left).sum(axis=1)
        n_left = left.sum(axis=1)
        ok = ok & (n_left > 1)   # a single candidate: no choice to score
        ranks[:, i] = np.where(ok, _transition_score(n_greater, n_equal, n_left), 0.0)
        scored[:, i] = ok

    # mean of each sequence's scored transitions. Sequences are grouped by
    # their number of scored transitions and each group is summed along its
    # rows, which adds the numbers in the same order as np.mean does for a
    # single sequence (the corrected score counts exact ties, so the sums
    # must agree to the last bit)
    scores = np.full(n_seqs, np.nan)
    counts = scored.sum(axis=1)
    for count in np.unique(counts):
        if count == 0:
            continue
        group = counts == count
        block = np.ascontiguousarray(ranks[group][scored[group]].reshape(-1, count))
        scores[group] = np.add.reduce(block, axis=1) / count
    return scores
