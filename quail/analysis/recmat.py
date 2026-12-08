import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from ..helpers import nanmean
from ..distance import get_distance, feature_distances

def recall_matrix(egg, match='exact', distance=None, features=None):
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
        a weighted average of all presented items will be used, where the
        weights are derived from the similarity between the recalled item and
        each presented item.

    distance : None, str, callable or dict
        The distance function used to compare presented and recalled items.
        Applies only to 'best' and 'smooth' matching approaches.  None
        (default): each feature is compared with the egg's own distance
        function for it (egg.dist_funcs; 'euclidean' for a feature without
        one).  A single distance (anything quail.distance.get_distance
        accepts): used for all features.  A dictionary feature -> distance:
        replaces the egg's distance function for those features.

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

      For 'smooth': lists x presentation positions x 1.  Each value is the
      similarity (1 - distance) between a presented item and the recalled
      items, averaged over recalls.

    """

    if match in ['best', 'smooth']:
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
        return _recmat_smooth(egg.pres, egg.rec, features, distance, match)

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

def _recmat_smooth(presented, recalled, features, distance, match):

    if match == 'best':
        func = np.argmax
    elif match == 'smooth':
        func = np.nanmean

    simmtx = _similarity_smooth(presented, recalled, features, distance)


    if match == 'best':
        recmat = np.atleast_3d([func(s, 1) for s in simmtx]).astype(np.float64)
        recmat+=1
        recmat[np.isnan(simmtx).any(2)]=np.nan
    elif match == 'smooth':
        recmat = np.atleast_3d([func(s, 0) for s in simmtx]).astype(np.float64)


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

def _similarity_smooth(presented, recalled, features, distance):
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
            r = r_list.dropna().apply(get_feature).to_numpy()
            r = np.vstack(list(filter(lambda x: (x is not np.nan) and (np.size(x) > 0), r)))
            tmp = 1 - _distances(r, p, specs[i])
            res[li, i, :tmp.shape[0], :] =  tmp
    # mean over the features, leaving out a feature a recalled item has no
    # value for (NaN, e.g. the 'Temporal' value of an item that was not
    # presented); a recall without any value stays NaN
    return nanmean(res, 1)
