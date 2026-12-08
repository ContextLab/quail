import numpy as np
from .recmat import recall_matrix, list_lengths
from ..helpers import nanmean

def accuracy_helper(egg, match='exact', distance=None,
                    features=None, posgroup=None):
    """
    Computes proportion of words recalled

    For 'exact' and 'best' matching this is the number of distinct presented
    items that were recalled, divided by the number of items presented on
    that list (lists may differ in length).

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    match : str (exact, best or smooth)
        Matching approach to compute recall matrix.  If exact, the presented and
        recalled items must be identical (default).  If best, the recalled item
        that is most similar to the presented items will be selected. If smooth,
        a weighted average of all presented items will be used, where the
        weights are derived from the similarity between the recalled item and
        each presented item.

    distance : None, str, callable or dict
        The distance function used to compare presented and recalled items.
        Applies only to 'best' and 'smooth' matching approaches.  None
        (default) uses the egg's own distance function for each feature
        (egg.dist_funcs); a single distance is used for all features; a
        dictionary feature -> distance replaces the egg's distance function
        for those features.  See quail.distance.get_distance for what a
        distance can be.

    posgroup : list or None
        One label per presentation position.  If given, accuracy is computed
        separately for each group of positions: of the items presented at
        the positions with that label, the proportion that was recalled (the
        whole recall list counts, whatever the output position).  For
        'smooth' matching it is the mean of the smoothed recall matrix over
        the group's positions.  A list that is too short to have any item of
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

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features' : 'item'})
    recmat = recall_matrix(egg, **opts)

    if posgroup is not None:
        posgroup = list(posgroup)
        if match not in ['exact', 'best', 'smooth']:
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
                if match == 'smooth':
                    result[row, col] = np.mean([np.ravel(lst[i - 1])[0] for i in positions])
                else:
                    result[row, col] = len(recalled.intersection(positions)) / len(positions)
        return nanmean(result, axis=0)

    if match in ['exact', 'best']:
        result = [acc(lst, n) for lst, n in zip(recmat, list_lengths(egg))]
    elif match == 'smooth':
        result = np.mean(recmat, axis=1)
    else:
        raise ValueError('Match must be set to exact, best or smooth.')

    return nanmean(result, axis=0)
