import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from ..distance import dist_funcs as distdict
from ..helpers import nanmean


def fingerprint_helper(egg, permute=False, n_perms=1000,
                       match='exact', distance='euclidean', features=None,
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
        How recalled items are mapped onto presented items. If exact
        (default), a recalled item is the presented item with the same 'item'
        value; a recalled item that was not presented is an intrusion, and
        the transitions into and out of it are not scored. If best,
        each recalled item is mapped, separately for every feature, to the
        presented item whose value of that feature is closest (using the
        egg's distance function for that feature), so recalled items need
        that feature.

    distance : str
        Not used by this analysis: every feature is compared with its own
        distance function (egg.dist_funcs).  Accepted so that all analyses
        can be called the same way.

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

    args = [(pres, rec, features, egg.dist_funcs, distdict, permute, n_perms,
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
        metric = distdict_module[dist_funcs[feature]]
        p = _feature_matrix(cells, feature)
        distmat = cdist(p, p, metric)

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
        perms = np.array([_clustering_score(distmat, rng.permutation(r_idxs))
                          for _ in range(n_perms)])
        perms = perms[~np.isnan(perms)]
        if len(perms) > 0:
            weights[fdx] = (np.sum(perms < real) + 0.5 * np.sum(perms == real)) / len(perms)

    return weights


def _feature_matrix(cells, feature):
    """Feature values of cells as an (items x dimensions) array"""
    f = np.array([cell[feature] for cell in cells])
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    return f


INTRUSION = -1


def _match_exact(pres_items, rec_items):
    """
    Index of the presented item for each recalled item, in order of recall;
    INTRUSION (-1) for a recalled item that was not presented
    """
    try:
        p_map = {item: i for i, item in enumerate(pres_items)}
        return [p_map.get(item, INTRUSION) for item in rec_items]
    except TypeError:
        # unhashable items (e.g. lists)
        return [pres_items.index(item) if item in pres_items else INTRUSION
                for item in rec_items]


def _match_best(p, rec_cells, feature, metric):
    """Index of the closest presented item (rows of p) for each recalled item"""
    if len(rec_cells) == 0:
        return []
    r = _feature_matrix(rec_cells, feature)
    matchmat = cdist(r, p, metric)  # recalls x presented items
    usable = ~np.isnan(matchmat).all(axis=1)
    return [int(np.nanargmin(row)) for row in matchmat[usable]]


def _clustering_score(distmat, r_idxs):
    """
    Mean clustering score over the transitions of one recall sequence.

    distmat : presented items x presented items distances along one feature
    r_idxs : indices of the presented items, in order of recall; a negative
        index (INTRUSION) marks a recalled item that was not presented

    For each transition (current -> next), the candidates are the presented
    items that have not been recalled yet (without the current item). The
    score is the rank of the next item among the candidates by closeness to
    the current item, divided by the number of candidates: 1 if the closest
    candidate was recalled next, 1/n if the farthest of n was. Tied
    candidates share the average of their ranks. A transition is scored only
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
        ranks.append((n_greater + (n_equal + 1) / 2.0) / len(dists_filt))
    if len(ranks) == 0:
        return np.nan
    return float(np.mean(ranks))
