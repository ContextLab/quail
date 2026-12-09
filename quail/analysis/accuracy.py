import numpy as np
from .recmat import recall_matrix, list_lengths
from .smooth import smooth_weights, recalled_mass
from ..helpers import nanmean

def accuracy_helper(egg, match='exact', distance=None,
                    features=None, posgroup=None, similarity=None, tau=None):
    """
    Computes proportion of words recalled

    For 'exact' and 'best' matching this is the number of distinct presented
    items that were recalled, divided by the number of items presented on
    that list (lists may differ in length).

    For 'smooth' matching, the r-th recalled item of a list counts as a
    recall of the p-th presented item with the weight W[r, p] (similarity
    weights that sum to 1 over the presented items; see
    quail.analysis.smooth).  The expected recall of presented item p is
    min(1, sum_r W[r, p]), and the accuracy of the list is the mean of that
    over its presented items.  The cap at 1 keeps an item from counting
    more than once, as a repeated recall does not in exact matching.  When
    every recalled item has the weight 1 on one presented item, this is the
    accuracy of exact matching.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    match : str (exact, best or smooth)
        Matching approach to compute recall matrix.  If exact, the presented and
        recalled items must be identical (default).  If best, the recalled item
        that is most similar to the presented items will be selected. If smooth,
        every recalled item matches every presented item of its list with a
        weight proportional to their similarity (see `similarity` and the
        definition above).

    distance : None, str, callable or dict
        The distance function used to compare presented and recalled items.
        Applies to 'best' and 'smooth' matching (for 'smooth' it sets the
        default similarity and is the distance of the 'exp' similarity).
        None
        (default) uses the egg's own distance function for each feature
        (egg.dist_funcs); a single distance is used for all features; a
        dictionary feature -> distance replaces the egg's distance function
        for those features.  See quail.distance.get_distance for what a
        distance can be.

    features : str or list of str
        Features to compare presented and recalled items on ('best' and
        'smooth' matching).  Default: all features of the egg.

    similarity : None, str or callable
        Similarity metric of 'smooth' matching: 'correlation', 'cosine',
        'exp' (exp(-tau * distance), with the distance given by `distance`)
        or a function f(a, b) returning the matrix of similarities between
        the rows of a (recalled items) and the rows of b (presented items).
        None (default): derived from each feature's distance (a
        'correlation' or 'cosine' distance gives that similarity, any other
        distance gives 'exp').  Negative similarities are set to zero.

    tau : None or float
        Rate of the 'exp' similarity.  None (default): 30 divided by the median recalled-to-presented distance of each list (see quail.analysis.smooth); a positive number is used as given.

    posgroup : list or None
        One label per presentation position.  If given, accuracy is computed
        separately for each group of positions: of the items presented at
        the positions with that label, the proportion that was recalled (the
        whole recall list counts, whatever the output position).  For
        'smooth' matching it is the mean of the expected recall,
        min(1, sum_r W[r, p]), over the group's positions.  A list that is too short to have any item of
        a group gets NaN for it.

    Returns
    ----------
    prop_recalled : numpy array
      proportion of words recalled: one value, or one value per position
      group in order of first appearance in posgroup

    """

    def acc(lst, n_items):
        if n_items == 0:
            return np.nan
        return len([i for i in np.unique(lst) if 1 <= i <= n_items]) / n_items

    if match == 'smooth':
        # expected recall of every presented item (lists x positions)
        weights = smooth_weights(egg, features=features, distance=distance,
                                 similarity=similarity, tau=tau)
        expected = [recalled_mass(w) for w in weights]
        if posgroup is None:
            result = [np.mean(e) if len(e) else np.nan for e in expected]
            return nanmean(result, axis=0)
        posgroup = list(posgroup)
        groups = list(dict.fromkeys(posgroup))
        result = np.full((len(expected), len(groups)), np.nan)
        for row, e in enumerate(expected):
            for col, group in enumerate(groups):
                values = [e[i] for i, label in enumerate(posgroup)
                          if label == group and i < len(e)]
                if values:
                    result[row, col] = np.mean(values)
        return nanmean(result, axis=0)

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features' : 'item'})
    recmat = recall_matrix(egg, **opts)

    if posgroup is not None:
        posgroup = list(posgroup)
        if match not in ['exact', 'best']:
            raise ValueError('Match must be set to exact, best or smooth.')
        groups = list(dict.fromkeys(posgroup))
        result = np.full((len(recmat), len(groups)), np.nan)
        for row, (lst, n) in enumerate(zip(recmat, list_lengths(egg))):
            recalled = set(np.unique(lst[~np.isnan(lst)]).tolist())
            for col, group in enumerate(groups):
                # presentation positions (1-indexed) of the group's items
                positions = [i + 1 for i, label in enumerate(posgroup)
                             if label == group and i < n]
                if len(positions) == 0:
                    continue
                result[row, col] = len(recalled.intersection(positions)) / len(positions)
        return nanmean(result, axis=0)

    if match in ['exact', 'best']:
        result = [acc(lst, n) for lst, n in zip(recmat, list_lengths(egg))]
    else:
        raise ValueError('Match must be set to exact, best or smooth.')

    return nanmean(result, axis=0)
