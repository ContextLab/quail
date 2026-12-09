import numpy as np
from .recmat import recall_matrix, list_lengths
from .smooth import smooth_weights, smooth_lagcrp
from ..helpers import nanmean

def counted_transitions(rec, n_items):
    """
    The transitions of one recall list that count for lag-based analyses
    (lag-CRP, lag-CRL).

    A transition between two successive recalls counts only when both are
    correct recalls (items from the list) that have not been recalled earlier
    in the same list.

    Parameters
    ----------
    rec : sequence of floats
        Presentation positions (1-indexed) in order of recall; NaN marks an
        intrusion (in place) or padding (at the end)

    n_items : int
        Number of items presented on this list

    Yields
    ----------
    i : int
        Output position (0-indexed) of the first recall of the transition;
        the transition is from rec[i] to rec[i + 1]
    a, b : int
        Presentation positions (1-indexed) of the two recalls; the lag is
        b - a
    available : numpy array of ints
        Presentation positions (1-indexed) not yet recalled when the
        transition was made (b is one of them, a is not)
    """
    rec = np.asarray(rec, dtype=float).ravel()

    def position(x):
        if np.isfinite(x) and x == int(x) and 1 <= x <= n_items:
            return int(x)
        return None

    recalled = np.zeros(n_items + 1, dtype=bool)  # indexed by position

    for i in range(len(rec) - 1):
        a, b = position(rec[i]), position(rec[i + 1])
        a_is_new = a is not None and not recalled[a]
        if a is not None:
            recalled[a] = True
        # both items must be correct recalls made for the first time
        # (recalled[b] also covers an immediate repeat, b == a)
        if not a_is_new or b is None or recalled[b]:
            continue
        yield i, a, b, np.flatnonzero(~recalled[1:]) + 1

def check_ts(ts, width):
    """
    Largest absolute lag to return: `ts`, or `width` (the list length) if ts
    is not given.  Raises ValueError unless it is an integer from 1 to width.
    """
    if not ts:
        return int(width)
    if ts != int(ts) or not 1 <= ts <= width:
        raise ValueError('ts must be an integer between 1 and the list '
                         'length (%d), got %r' % (width, ts))
    return int(ts)

def lagcrp_helper(egg, match='exact', distance=None,
                  ts=None, features=None, similarity=None, tau=None):
    """
    Computes probabilities for each transition distance (probability that a word
    recalled will be a given distance--in presentation order--from the previous
    recalled word).

    For the 'exact' and 'best' matching approaches this is the lag-CRP of
    Kahana (1996).  A transition between two successive recalls is counted
    only when both are correct recalls (items from the list) that have not
    been recalled earlier in the same list.  For every counted transition,
    each list position that has not been recalled yet adds one to the
    denominator of its lag.  Transitions to or from intrusions (recalled
    items that were not on the list) and repeated recalls are left out of
    both the numerator and the denominator.  A lag whose transition was
    never possible in a list (denominator 0) is NaN for that list; this is
    always the case for lag 0 and for the two outermost lags (plus and minus
    the list length), and for every lag of a list with no countable
    transition.  When lists are averaged, NaNs are skipped, so a lag is NaN
    in the average only if it was never possible in any of the lists.

    For 'smooth' matching, the r-th recalled item of a list counts as a
    recall of the p-th presented item with the weight W[r, p] (similarity
    weights that sum to 1 over the presented items; see
    quail.analysis.smooth).  "Already recalled" becomes a quantity: the
    mass of item p recalled before output position r is
    m_r[p] = min(1, sum_{s<r} W[s, p]), and recall r is a first recall of
    item p with the weight new_r[p] = W[r, p] * (1 - m_r[p]).  Every pair
    of successive recalls (r, r + 1) and every pair of different presented
    items p != q adds

    - new_r[p] * new_{r+1}[q] to the numerator of the lag q - p (the
      transition p -> q was made), and
    - new_r[p] * sum_{q0 != p} new_{r+1}[q0] * avail(q | q0) to the
      denominator of the lag q - p (the transition p -> q was possible),
      where avail(q | q0) is 1 if q == q0 and 1 - m_{r+1}[q] otherwise.

    The result is numerator / denominator, NaN where the denominator is 0;
    the values lie between 0 and 1.  When every recalled item has the
    weight 1 on one presented item, m is 1 for the items recalled so far
    and 0 for the others, and the rule is the one above: the result is the
    lag-CRP of exact matching.  A recalled item that is not similar to any
    presented item (all weights 0) acts as an intrusion.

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

    ts : int or None
        Largest absolute lag to return.  The result covers lags -ts..ts.
        Default (None) is the list length.  Must be between 1 and the list
        length.

    Returns
    ----------
    prec : numpy array
      each float is the probability of a transition distance; distances run
      from -ts to ts.  Lags that were never possible (including lag 0) are
      NaN

    """

    def lagcrp(rec, n_items, width):
        """
        Lag-CRP for one recall list.

        rec : presentation positions (1-indexed) in order of recall; NaN
            marks an intrusion (in place) or padding (at the end)
        n_items : number of items presented on this list
        width : largest lag in the output (the padded list length)
        """
        actual = np.zeros(2 * width + 1)
        possible = np.zeros(2 * width + 1)

        for i, a, b, available in counted_transitions(rec, n_items):
            actual[b - a + width] += 1
            possible[available - a + width] += 1

        # a lag that was never possible (0/0) is NaN, not 0; lag 0 never is
        crp = np.full(2 * width + 1, np.nan)
        np.divide(actual, possible, out=crp, where=possible > 0)
        return crp

    width = egg.list_length
    ts = check_ts(ts, width)

    if match == 'smooth':
        weights = smooth_weights(egg, features=features, distance=distance,
                                 similarity=similarity, tau=tau)
        result = [smooth_lagcrp(w, width)[width - ts:width + ts + 1]
                  for w in weights]
        return nanmean(result, axis=0)

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features' : 'item'})
    recmat = recall_matrix(egg, **opts)
    if match in ['exact', 'best']:
        lengths = list_lengths(egg)
        result = [lagcrp(lst, n, width)[width - ts:width + ts + 1]
                  for lst, n in zip(recmat, lengths)]
    else:
        raise ValueError('Match must be set to exact, best or smooth.')
    return nanmean(result, axis=0)
