import numpy as np
from .recmat import recall_matrix, list_lengths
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
                  ts=None, features=None):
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

    def nlagcrp(distmat, ts=None):

        def lagcrp_model(s):
            idx = list(range(0, -s, -1))
            return np.array([list(range(i, i+s)) for i in idx])

        # remove nan columns
        distmat = distmat[:,~np.all(np.isnan(distmat), axis=0)].T

        model = lagcrp_model(distmat.shape[1])
        lagcrp = np.zeros(ts * 2)
        for rdx in range(len(distmat)-1):
            item = distmat[rdx, :]
            next_item = distmat[rdx+1, :]
            if not np.isnan(item).any() and not np.isnan(next_item).any():
                outer = np.outer(item, next_item)
                lagcrp += np.array(list(map(lambda lag: np.mean(outer[model==lag]), range(-ts, ts))))
        lagcrp /= ts
        lagcrp = list(lagcrp)
        lagcrp.insert(int(len(lagcrp) / 2), np.nan)
        return np.array(lagcrp)

    width = egg.list_length
    ts = check_ts(ts, width)

    opts = dict(match=match, distance=distance, features=features)
    if match == 'exact':
        opts.update({'features' : 'item'})
    recmat = recall_matrix(egg, **opts)
    if match in ['exact', 'best']:
        lengths = list_lengths(egg)
        result = [lagcrp(lst, n, width)[width - ts:width + ts + 1]
                  for lst, n in zip(recmat, lengths)]
    elif match == 'smooth':
        result = np.atleast_2d(np.mean([nlagcrp(r, ts=ts) for r in recmat], 0))
    else:
        raise ValueError('Match must be set to exact, best or smooth.')
    return nanmean(result, axis=0)
