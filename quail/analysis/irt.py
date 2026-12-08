import numpy as np
from .recmat import recall_matrix, list_lengths
from .lagcrp import counted_transitions, check_ts
from ..helpers import nanmean, has_item


def _response_gaps(egg, irt_from='onset', match='exact'):
    """
    Inter-response times of every list of an egg.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze; must have recall onset times (egg.rec_onsets)

    irt_from : str ('onset' or 'offset')
        'onset': the time from the onset of one response to the onset of the
        next.  'offset': the time from the offset (end) of one response to
        the onset of the next, i.e. the silent gap between them; needs
        egg.rec_offsets.

    match : str
        Only 'exact' is supported.

    Returns
    ----------
    gaps : list (one entry per list, in the order of egg.rec) of numpy arrays
        gaps[i][k] is the time in seconds between response k and response
        k + 1 (0-indexed) of list i; one value fewer than the list has
        responses.  NaN where a time is not known.
    """
    if match != 'exact':
        raise NotImplementedError(
            "The response-time analyses ('irt' and 'lagcrl') support only "
            "match='exact', got match=%r" % (match,))
    if irt_from not in ('onset', 'offset'):
        raise ValueError("irt_from must be 'onset' or 'offset', got %r"
                         % (irt_from,))
    onsets = getattr(egg, 'rec_onsets', None)
    if onsets is None:
        raise ValueError('This egg has no recall times: the response-time '
                         "analyses ('irt' and 'lagcrl') need an egg made "
                         'with rec_onsets')
    if irt_from == 'offset':
        ends = getattr(egg, 'rec_offsets', None)
        if ends is None:
            raise ValueError("irt_from='offset' needs recall offset times, "
                             'and this egg has none (it was made without '
                             'rec_offsets)')
    else:
        ends = onsets

    gaps = []
    for items, start, end in zip(egg.rec.values, onsets.values, ends.values):
        # responses in order of output; cells without an item are left out,
        # as they are from the recall matrix
        keep = np.array([has_item(cell) for cell in items], dtype=bool)
        start = np.asarray(start, dtype=float)[keep]
        end = np.asarray(end, dtype=float)[keep]
        gaps.append(start[1:] - end[:-1])
    return gaps


def irt_helper(egg, match='exact', distance='euclidean', features=None,
               irt_from='onset', n_transitions=None):
    """
    Computes the inter-response time for each output transition: the time
    between the 1st and 2nd response of a list, between the 2nd and 3rd, and
    so on.

    This is a measure of the timing of the output, so every response counts,
    whatever was said: recalls of items that were not presented (intrusions)
    and repeated recalls are responses like any other.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze.  Must have recall onset times (rec_onsets), in
        seconds.

    match : str
        Only 'exact' is supported; anything else raises NotImplementedError.

    distance : str
        Not used (accepted for consistency with the other analyses).

    features : str or list of str
        Not used (accepted for consistency with the other analyses).

    irt_from : str ('onset' or 'offset')
        If 'onset' (default), the inter-response time is the onset of a
        response minus the onset of the previous response.  If 'offset', it
        is the onset of a response minus the offset (end) of the previous
        response, i.e. the silent gap between the two; this needs recall
        offset times (rec_offsets).

    n_transitions : int or None
        Number of output transitions to return.  Default (None) is the
        number of recall positions of the egg minus one.

    Returns
    ----------
    irt : numpy array
        Element k (0-indexed) is the inter-response time, in seconds, of
        output transition k + 1 (from response k + 1 to response k + 2),
        averaged over the lists that have such a transition.  NaN if no list
        has one.

    Raises
    ----------
    ValueError
        If the egg has no recall times, or irt_from='offset' and it has no
        recall offset times.
    NotImplementedError
        If match is not 'exact'.
    """
    gaps = _response_gaps(egg, irt_from=irt_from, match=match)
    if n_transitions is None:
        n_transitions = max(egg.rec.shape[1] - 1, 0)
    result = np.full((len(gaps), n_transitions), np.nan)
    for i, gap in enumerate(gaps):
        n = min(len(gap), n_transitions)
        result[i, :n] = gap[:n]
    if len(gaps) == 0:
        return np.full(n_transitions, np.nan)
    return nanmean(result, axis=0)


def lagcrl_helper(egg, match='exact', distance='euclidean', ts=None,
                  features=None, irt_from='onset'):
    """
    Computes the conditional response latency (lag-CRL): the mean
    inter-response time of transitions as a function of their lag (the
    distance, in presentation order, between the two recalled items).

    The transitions that count are exactly those of the lag-CRP analysis
    (see lagcrp_helper): both recalls are items from the list that have not
    been recalled earlier in the same list.  Transitions to or from
    intrusions and repeated recalls are left out.  For each list, the
    inter-response times of the counted transitions are averaged per lag; a
    lag with no transition in a list (always the case for lag 0 and for
    plus and minus the list length) is NaN for that list.  When lists are
    averaged, NaNs are skipped, so each list with at least one transition at
    a lag has the same weight at that lag.

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze.  Must have recall onset times (rec_onsets), in
        seconds.

    match : str
        Only 'exact' is supported; anything else raises NotImplementedError.

    distance : str
        Not used (accepted for consistency with the other analyses).

    ts : int or None
        Largest absolute lag to return.  The result covers lags -ts..ts.
        Default (None) is the list length.  Must be between 1 and the list
        length.

    features : str or list of str
        Not used (accepted for consistency with the other analyses).

    irt_from : str ('onset' or 'offset')
        If 'onset' (default), the inter-response time is the onset of a
        recall minus the onset of the previous recall.  If 'offset', it is
        the onset of a recall minus the offset (end) of the previous recall,
        i.e. the silent gap between the two; this needs recall offset times
        (rec_offsets).

    Returns
    ----------
    crl : numpy array
        Each float is the mean inter-response time, in seconds, of the
        transitions of one lag; lags run from -ts to ts.  Lags with no
        transition (including lag 0) are NaN.

    Raises
    ----------
    ValueError
        If the egg has no recall times, or irt_from='offset' and it has no
        recall offset times, or ts is out of range.
    NotImplementedError
        If match is not 'exact'.
    """
    gaps = _response_gaps(egg, irt_from=irt_from, match=match)
    width = egg.list_length
    ts = check_ts(ts, width)

    recmat = recall_matrix(egg, match='exact', features='item')
    lengths = list_lengths(egg)

    result = np.full((len(gaps), 2 * width + 1), np.nan)
    for li, (rec, n, gap) in enumerate(zip(recmat, lengths, gaps)):
        total = np.zeros(2 * width + 1)
        count = np.zeros(2 * width + 1)
        for i, a, b, available in counted_transitions(rec, n):
            # a transition whose time is not known does not count
            if i < len(gap) and np.isfinite(gap[i]):
                total[b - a + width] += gap[i]
                count[b - a + width] += 1
        np.divide(total, count, out=result[li], where=count > 0)
    result = result[:, width - ts:width + ts + 1]
    if len(gaps) == 0:
        return np.full(2 * ts + 1, np.nan)
    return nanmean(result, axis=0)
