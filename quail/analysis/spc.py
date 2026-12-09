import numpy as np
import pandas as pd
from .recmat import recall_matrix
from .smooth import smooth_weights, smooth_spc
from ..helpers import nanmean


def spc_helper(egg, match='exact', distance=None,
               features=None, similarity=None, tau=None):
    """
    Computes probability of a word being recalled (in the appropriate recall list), given its presentation position

    For 'smooth' matching, the r-th recalled item of a list counts as a
    recall of the p-th presented item with the weight W[r, p] (similarity
    weights that sum to 1 over the presented items; see
    quail.analysis.smooth).  The value for presentation position p is the
    expected recall of that item, min(1, sum_r W[r, p]).  The cap at 1
    keeps an item from counting more than once, as a repeated recall does
    not in exact matching.  When every recalled item has the weight 1 on
    one presented item, this is the serial position curve of exact
    matching.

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

    Returns
    ----------
    prec : numpy array
      each number represents the probability of recall for a word presented in given position/index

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

    def spc(lst, list_idx):
        actual_length = get_list_length(list_idx)
        # Initialize with NaN for all positions
        d = np.full(len(egg.pres.values[0]), np.nan, dtype=float)
        # Set valid positions to 0
        d[:actual_length] = 0
        # Mark recalled positions as 1
        inds = np.array(lst[~np.isnan(lst)]).astype(int)
        valid_inds = inds[(inds >= 1) & (inds <= actual_length)]
        d[valid_inds - 1] = 1
        return d

    if match == 'smooth':
        weights = smooth_weights(egg, features=features, distance=distance,
                                 similarity=similarity, tau=tau)
        width = len(egg.pres.values[0])
        return nanmean([smooth_spc(w, width) for w in weights], 0)

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features': 'item'})
    recmat = recall_matrix(egg, **opts)

    if match in ['exact', 'best']:
        result = [spc(lst, i) for i, lst in enumerate(recmat)]
    else:
        raise ValueError('Match must be set to exact, best or smooth.')
    return nanmean(result, 0)
