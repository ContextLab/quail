import numpy as np
import pandas as pd
from .recmat import recall_matrix
from .smooth import smooth_weights, smooth_pnr
from ..helpers import nanmean


def pnr_helper(egg, position, match='exact',
               distance=None, features=None, similarity=None, tau=None):

    """
    Computes probability of a word being recalled nth (in the appropriate recall
    list), given its presentation position.  Note: zero indexed

    For 'smooth' matching, the r-th recalled item of a list counts as a
    recall of the p-th presented item with the weight W[r, p] (similarity
    weights that sum to 1 over the presented items; see
    quail.analysis.smooth).  The probability that the n-th recall is the
    item presented at position p is W[n, p]; it is 0 for every position
    when the list has no n-th recall, or when the n-th recalled item is not
    similar to any presented item.  When every recalled item has the weight
    1 on one presented item, this is the result of exact matching.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    position : int
        Position of item to be analyzed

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

    Returns
    ----------
    prob_recalled : numpy array
      each number represents the probability of nth recall for a word presented in given position/index

    """

    def get_list_length(list_idx):
        """Get actual list length by counting non-nan items"""
        pres_row = egg.pres.iloc[list_idx]
        length = 0
        for item in pres_row:
            if isinstance(item, dict) and 'item' in item:
                if not (isinstance(item['item'], float) and pd.isna(item['item'])):
                    length += 1
                else:
                    break
            else:
                break
        return length

    def pnr(lst, position, list_idx):
        actual_length = get_list_length(list_idx)
        # Initialize with NaN for all positions up to max list length
        result = [np.nan] * egg.list_length
        # Set valid positions
        for pos in range(1, actual_length + 1):
            result[pos - 1] = 1 if pos == lst[position] else 0
        return result

    if match == 'smooth':
        weights = smooth_weights(egg, features=features, distance=distance,
                                 similarity=similarity, tau=tau)
        return nanmean([smooth_pnr(w, position, egg.list_length)
                        for w in weights], axis=0)

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features': 'item'})
    recmat = recall_matrix(egg, **opts)

    if match in ['exact', 'best']:
        result = [pnr(lst, position, i) for i, lst in enumerate(recmat)]
    else:
        raise ValueError('Match must be set to exact, best or smooth.')
    return nanmean(result, axis=0)
