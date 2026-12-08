import numpy as np
from .recmat import recall_matrix, list_lengths
from ..helpers import nanmean

def accuracy_helper(egg, match='exact', distance='euclidean',
                    features=None):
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

    distance : str
        The distance function used to compare presented and recalled items.
        Applies only to 'best' and 'smooth' matching approaches.  Can be any
        distance function supported by numpy.spatial.distance.cdist.

    Returns
    ----------
    prop_recalled : numpy array
      proportion of words recalled

    """

    def acc(lst, n_items):
        if n_items == 0:
            return np.nan
        return len([i for i in np.unique(lst) if 1 <= i <= n_items]) / n_items

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features' : 'item'})
    recmat = recall_matrix(egg, **opts)

    if match in ['exact', 'best']:
        result = [acc(lst, n) for lst, n in zip(recmat, list_lengths(egg))]
    elif match == 'smooth':
        result = np.mean(recmat, axis=1)
    else:
        raise ValueError('Match must be set to exact, best or smooth.')

    return nanmean(result, axis=0)
