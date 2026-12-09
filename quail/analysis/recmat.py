import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from ..helpers import nanmean
from ..distance import get_distance, feature_distances

def recall_matrix(egg, match='exact', distance=None, features=None,
                  similarity=None, tau=None):
    """
    Computes recall matrix given list of presented and list of recalled words

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    match : str (exact, best or smooth)
        Matching approach to compute recall matrix.  If exact, the presented and
        recalled items must be identical (default).  If best, the recalled item
        that is most similar to the presented items will be selected. If smooth,
        every recalled item matches every presented item of its list with a
        weight proportional to their similarity (see quail.analysis.smooth).

    distance : None, str, callable or dict
        The distance function used to compare presented and recalled items.
        Applies to 'best' and 'smooth' matching (for 'smooth' it sets the
        default similarity and is the distance of the 'exp' similarity).
        None
        (default): each feature is compared with the egg's own distance
        function for it (egg.dist_funcs; 'euclidean' for a feature without
        one).  A single distance (anything quail.distance.get_distance
        accepts): used for all features.  A dictionary feature -> distance:
        replaces the egg's distance function for those features.

    features : str or list of str
        Features to compare the items on ('best' and 'smooth' matching).
        Default: all features of the egg.

    similarity : None, str or callable
        Similarity metric of 'smooth' matching: 'correlation', 'cosine',
        'exp' (exp(-tau * distance)) or a function f(a, b) returning the
        matrix of similarities between the rows of a (recalled items) and
        of b (presented items).  None (default): derived from each
        feature's distance (a 'correlation' or 'cosine' distance gives
        that similarity, any other distance gives 'exp').

    tau : None or float
        Rate of the 'exp' similarity.  None (default): 30 divided by the median recalled-to-presented distance of each list (see quail.analysis.smooth); a positive number is used as given.

    Returns
    ----------
    recall_matrix : numpy array of floats
      For 'exact': lists x recall positions.  Each value is the presentation
      position (1-indexed) of the recalled item, in order of recall.  NaN
      marks a recalled item that was not presented on that list (an
      intrusion, kept in its place in the recall sequence) and the unused
      positions after the last recall.  If an item was presented more than
      once in a list, its first recall gets the position of its first
      presentation, its second recall that of its second presentation, and
      so on; a further recall gets the first position again (a repeat).

      For 'best': lists x recall positions x 1.  Each value is the
      presentation position (1-indexed) of the presented item most similar to
      the recalled item; NaN marks unused recall positions.

      For 'smooth': lists x recall positions x presentation positions.
      Entry [l, r, p] is the weight W[r, p] with which the r-th recalled
      item of list l counts as a recall of the p-th presented item: the
      similarity of the two (negative similarities set to zero, averaged
      over the features), normalized so that the weights of a recalled
      item sum to 1 over the presented items of its list (0 for a recalled
      item that is not similar to any of them).  NaN marks unused recall
      positions and presentation positions past the end of a short list.
      See quail.analysis.smooth for the full definition.

    """

    if match == 'smooth':
        from .smooth import smooth_weights
        weights = smooth_weights(egg, features=features, distance=distance,
                                 similarity=similarity, tau=tau)
        recmat = np.full((len(weights), egg.rec.shape[1], egg.pres.shape[1]),
                         np.nan)
        for i, w in enumerate(weights):
            recmat[i, :w.shape[0], :w.shape[1]] = w
        return recmat

    if match == 'best':
        if not features:
            features = [k for k,v in egg.pres.loc[0][0].values[0].items() if k!='item']
            if not features:
                raise ValueError('No features found.  Cannot match with best or smooth strategy')

    if not isinstance(features, list):
        features = [features]

    if match=='exact':
        features=['item']
        return _recmat_exact(egg.pres, egg.rec, features)
    else:
        distance = feature_distances(getattr(egg, 'dist_funcs', None), distance)
        return _recmat_best(egg.pres, egg.rec, features, distance)

def list_lengths(egg):
    """
    Number of items actually presented on each list (each row of egg.pres).

    Lists shorter than the longest list are padded with NaN items; the
    padding is not counted.
    """
    def length(row):
        n = 0
        for item in row:
            if isinstance(item, dict) and 'item' in item and not (
                    isinstance(item['item'], float) and pd.isna(item['item'])):
                n += 1
            else:
                break
        return n
    return [length(row) for row in egg.pres.values]

def _recmat_exact(presented, recalled, features):
    lists = presented.index.to_numpy()
    cols = max(presented.shape[1], recalled.shape[1])
    result = np.empty((presented.shape[0], cols))*np.nan
    for li, l in enumerate(lists):
        p_list = presented.loc[l]
        r_list = recalled.loc[l]
        for i, feature in enumerate(features):
            get_feature = lambda x: np.array(x[feature]) if not np.array(pd.isnull(x['item'])).any() else np.nan
            p = np.vstack(p_list.apply(get_feature).to_numpy())
            r = r_list.dropna().apply(get_feature).to_numpy()
            r = np.vstack(list(filter(lambda x: (x is not np.nan) and (np.size(x) > 0), r)))
            try:
                m = [np.where((p==x).all(axis=1))[0] for x in r]
            except AttributeError:
                m = []
            # an item presented more than once: its k-th recall is its k-th
            # presentation (a further recall repeats the first one)
            n_recalled = {}
            positions = []
            for x in m:
                if len(x) == 0:
                    positions.append(np.nan)
                    continue
                k = n_recalled.get(x[0], 0)
                n_recalled[x[0]] = k + 1
                positions.append(x[k] + 1 if k < len(x) else x[0] + 1)
            result[li, :len(m)] = positions
    return result

def _recmat_best(presented, recalled, features, distance):
    simmtx = _similarity_best(presented, recalled, features, distance)
    recmat = np.atleast_3d([np.argmax(s, 1) for s in simmtx]).astype(np.float64)
    recmat+=1
    recmat[np.isnan(simmtx).any(2)]=np.nan
    return recmat

def _distances(r, p, spec):
    """
    Distances between recalled (rows of r) and presented items (rows of p).

    A name that scipy knows ('euclidean', 'correlation', 'cosine', ...) goes
    to cdist as it is; anything else is resolved with get_distance.
    """
    metric = get_distance(spec)
    if isinstance(spec, str) and (spec in ('euclidean', 'correlation')
                                  or hasattr(metric, 'cdist_metric')):
        return cdist(r, p, spec)
    from .clustering import _pairwise_distances
    return _pairwise_distances(r, p, metric)

def _similarity_best(presented, recalled, features, distance):
    # distance: a single distance for all features, or feature -> distance
    # (features without one are compared with 'euclidean')
    if isinstance(distance, dict):
        specs = [distance.get(feature, 'euclidean') for feature in features]
    else:
        specs = ['euclidean' if distance is None else distance] * len(features)
    lists = presented.index.to_numpy()
    res = np.empty((len(lists), len(features), recalled.iloc[0].shape[0], presented.iloc[0].shape[0]))*np.nan
    for li, l in enumerate(lists):
        p_list = presented.loc[l]
        r_list = recalled.loc[l]
        for i, feature in enumerate(features):
            get_feature = lambda x: np.array(x[feature]) if np.array(pd.notna(x['item'])).any() else np.nan
            p = np.vstack(p_list.apply(get_feature).to_numpy())
            # the recalled items; one that does not have the feature at all
            # (e.g. a recalled word that was not presented, given without
            # features) has no value for it and keeps NaN
            cells = [x for x in r_list.dropna()
                     if np.array(pd.notna(x['item'])).any()]
            has = np.array([feature in x for x in cells], dtype=bool)
            r = [np.array(x[feature]) for x in cells if feature in x]
            r = [x for x in r if np.size(x) > 0]
            if len(r) == 0:
                continue
            if len(r) != has.sum():
                has = np.ones(len(r), dtype=bool)  # (empty values: as before)
            tmp = np.full((len(has), p.shape[0]), np.nan)
            tmp[has] = 1 - _distances(np.vstack(r), p, specs[i])
            res[li, i, :tmp.shape[0], :] =  tmp
    # mean over the features, leaving out a feature a recalled item has no
    # value for (NaN, e.g. the 'temporal' value of an item that was not
    # presented); a recall without any value stays NaN
    return nanmean(res, 1)
