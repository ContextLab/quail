#!/usr/bin/env python
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import warnings
from joblib import Parallel, delayed
import multiprocessing
from .egg import Egg
from .helpers import parse_egg, shuffle_egg
from .analysis.analysis import _analyze_chunk
from .analysis.clustering import fingerprint_helper
from .distance import dist_funcs as builtin_dist_funcs

# reordering methods and strategies understood by OptimalPresenter.order
ORDER_METHODS = ['permute', 'stick', 'best_stick', 'best_choice', 'random']
ORDER_STRATEGIES = ['random', 'stabilize', 'destabilize']

# with parallel=None, candidate orders are computed in parallel only when at
# least this many are requested (starting worker processes costs more than a
# small number of candidates takes to compute)
PARALLEL_MIN_PERMS = 1000


class Fingerprint(object):
    """
    Class for the memory fingerprint

    A memory fingerprint can be defined as a subject's tendency to cluster their
    recall responses with respect to more than one stimulus feature dimensions.
    What is a 'stimulus feature dimension' you ask? It is simply an attribute of
    the stimulus, such as its color, category, spatial location etc.

    Parameters
    ----------

    init : quail.Egg
        Data to initialize the fingerprint instance. If given, the fingerprint
        is computed from this egg (averaged over its subjects and lists), `n`
        is incremented by one and `state` is ignored. (default: None)

    features : list or str
        Names of the features to include in the fingerprint. 'all' (default)
        or None uses every feature of the egg the fingerprint is first computed
        from (`egg.feature_names`, in that order).

    state : np.array
        A starting fingerprint: one clustering score (a real number between 0
        and 1, inclusive) per feature. Only used if `init` is None. If a
        pandas Series is passed and `features` is 'all', the feature names are
        taken from its index. (default: None)

    n : int
        A counter specifying how many estimates went into `state`. It is the
        weight given to `state` when the fingerprint is updated, so a `state`
        passed with n=0 is replaced by the first update. (default: 0)

    permute : bool
        A boolean flag specifying whether to use permutations to compute the
        fingerprint from `init` (default: False)

    nperms : int
        Number of permutations to use if `permute` is True (default: 1000)

    parallel : bool
        Whether to compute the fingerprint of `init` in parallel
        (default: False)

    Attributes
    ----------

    state : np.array or None
        The current fingerprint: the mean of the fingerprints it has been
        initialized and updated with (None until there is one).

    features : list or None
        Names of the features, in the order of the values in `state`.

    n : int
        Number of estimates that have gone into `state`.

    history : list
        The fingerprint computed at initialization and by each update.
    """

    def __init__(self, init=None, features='all', state=None, n=0,
                 permute=False, nperms=1000, parallel=False):

        self.history = []

        if features is None or (isinstance(features, str) and features == 'all'):
            self.features = None
        elif isinstance(features, str):
            self.features = [features]
        else:
            self.features = list(features)

        if init is not None:
            self.state = self._compute(init, permute, nperms, parallel)
            self.history.append(self.state)
            n += 1
        else:
            self.state = state
            if self.features is None and isinstance(state, pd.Series):
                self.features = list(state.index)

        self.n = n

    def _compute(self, egg, permute, nperms, parallel):
        """Mean fingerprint of an egg, over this fingerprint's features"""
        if self.features is None:
            self.features = list(egg.feature_names)
        data = _analyze_chunk(egg,
                              analysis=fingerprint_helper,
                              analysis_type='fingerprint',
                              pass_features=True,
                              features=self.features,
                              permute=permute,
                              n_perms=nperms,
                              parallel=parallel)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(data.values.astype(float), 0)

    def update(self, egg, permute=False, nperms=1000,
                 parallel=False):
        """
        In-place method that updates fingerprint with new data

        The state is a running mean: after an update it equals
        (state * n + new) / (n + 1), where new is the fingerprint of `egg`, and
        n is then incremented. A fingerprint initialized from an egg and
        updated k-1 times is therefore the mean of those k fingerprints. If a
        feature's score is missing (NaN) in the new fingerprint, the current
        value for that feature is kept.

        Parameters
        ----------
        egg : quail.Egg
            Data to update fingerprint

        permute : bool
            Whether to use permutations to compute the fingerprint of `egg`
            (default: False)

        nperms : int
            Number of permutations to use if `permute` is True (default: 1000)

        parallel : bool
            Whether to compute the fingerprint of `egg` in parallel
            (default: False)

        Returns
        ----------
        None
        """

        next_weights = self._compute(egg, permute, nperms, parallel)

        if self.state is not None:

            state = np.asarray(self.state, dtype=float)
            if state.shape != next_weights.shape:
                if state.size != next_weights.size:
                    raise ValueError('The fingerprint has ' + str(state.size) +
                                     ' values but the new data has ' +
                                     str(next_weights.size) + ' features: ' +
                                     str(self.features))
                state = state.reshape(next_weights.shape)

            # running mean, weighting the current state by the number of
            # estimates that went into it
            updated = (state * self.n + next_weights) / (self.n + 1)

            # a missing value on either side leaves the other one unchanged
            updated = np.where(np.isnan(next_weights), state, updated)
            updated = np.where(np.isnan(state), next_weights, updated)
            self.state = updated

        else:

            self.state = next_weights

        # increment n
        self.n += 1

        # update the history
        self.history.append(next_weights)

    def get_features(self):
        return self.features

class OptimalPresenter(object):
    """
    A class that reorders stimulus lists with respect to a memory fingerprint

    Given a list of stimuli (an egg with one subject and one list) and a target
    fingerprint, the presenter returns the same stimuli in an order whose
    feature clustering matches the fingerprint ('stabilize'), opposes it
    ('destabilize') or is shuffled ('random'). See the `order` method.

    Parameters
    ----------

    strategy : str
        The reordering strategy: 'random' (default), 'stabilize' or
        'destabilize'. Can be changed with `set_strategy` or overridden in
        each call to `order`.

    features : list
        Names of the features that the values of the fingerprint refer to, in
        order. Only used if the fingerprint does not already have feature
        names (e.g. when a bare array is passed to `order`). (default: None)

    params : dict
        Parameters of the reordering methods, merged into the defaults:
        'alpha' (default 4), the exponent applied to the fingerprint when
        sampling features in the 'stick' methods; 'tau' (default 1), the
        exponent (or scale) applied to item similarities when sampling the
        next item; and 'fingerprint', a quail.Fingerprint (default: an empty
        one). (default: None)

    fingerprint : quail.Fingerprint
        The target fingerprint. Takes precedence over params['fingerprint'].
        (default: None)

    Attributes
    ----------

    strategy : str
        The current reordering strategy

    params : dict
        The current parameters ('alpha', 'tau' and 'fingerprint')
    """

    def __init__(self, strategy='random', features=None, params=None,
                 fingerprint=None):

        # set default params
        self.params = {
                        'alpha' : 4,
                        'tau' : 1,
                        'fingerprint' : Fingerprint()
                        }

        # update with user defined params
        if params is not None:
            self.params.update(params)

        if fingerprint is not None:
            self.params['fingerprint'] = fingerprint

        # name the fingerprint's features if it does not have names yet
        if features is not None:
            if self.params['fingerprint'].features is None:
                self.params['fingerprint'].features = features

        self.strategy = strategy

    def set_params(self, name, value):
        """
        Sets a parameter to a particular value
        """
        self.params[name]=value

    def get_params(self, name):
        """
        Returns the value of a parameter
        """
        return self.params[name]

    def set_strategy(self, strategy='random'):
        """
        Sets a reordering strategy
        """

        self.strategy = strategy

    def order(self, egg, method='permute', nperms=2500, strategy=None,
              distfun='correlation', fingerprint=None, parallel=None):
        """
        Reorders a list of stimuli to match a fingerprint

        Parameters
        ----------
        egg : quail.Egg
            The list to reorder (one subject, one list), with features

        method : str
            Method to re-sort list (default: permute):
            'permute' draws `nperms` random orders and keeps the one whose
            fingerprint is closest to (stabilize) or farthest from
            (destabilize) the target;
            'stick' builds a single order item by item, sampling a feature in
            proportion to the fingerprint and then a next item that is similar
            on that feature;
            'best_stick' builds `nperms` 'stick' orders and keeps the closest
            (or farthest);
            'best_choice' builds `nperms` orders item by item, sampling each
            next item according to the fingerprint it would give, and keeps
            the closest (or farthest);
            'random' shuffles.

        nperms : int
            Number of candidate orders. Used by the 'permute', 'best_stick'
            and 'best_choice' methods. (default: 2500)

        strategy : str or None
            The strategy to use to reorder the list.  This can be 'stabilize',
            'destabilize', 'random' or None.  If None, the self.strategy field
            will be used. (default: None)

        distfun : str or function
            The distance function to compare each candidate's fingerprint to
            the target fingerprint.  Can be any distance function supported by
            scipy.spatial.distance.cdist. For more info, see:
            https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html
            (default: correlation)

        fingerprint : quail.Fingerprint or np.array
            Fingerprint (or just the state of a fingerprint) to reorder by. If
            None, the list will be reordered according to the fingerprint
            attached to the presenter object.

        parallel : bool or None
            Whether to compute the candidate orders of the 'best_stick' and
            'best_choice' methods in parallel processes. If None (default),
            they are computed in parallel only when `nperms` is at least 1000.
            The result does not depend on this setting: for a given state of
            numpy's global random number generator (np.random.seed) the same
            order is returned either way.

        Returns
        ----------
        egg : quail.Egg
            Egg re-sorted to match fingerprint
        """

        # if strategy is not set explicitly, default to the class strategy
        if strategy is None:
            strategy = self.strategy

        if method not in ORDER_METHODS:
            raise ValueError('Unknown method: ' + repr(method) +
                             '. method must be one of: ' +
                             ', '.join(ORDER_METHODS))
        if strategy not in ORDER_STRATEGIES:
            raise ValueError('Unknown strategy: ' + repr(strategy) +
                             '. strategy must be one of: ' +
                             ', '.join(ORDER_STRATEGIES))

        if (strategy=='random') or (method=='random'):
            return shuffle_egg(egg)

        # the target fingerprint and the names of its features
        if fingerprint is None:
            fingerprint = self.get_params('fingerprint')
        if isinstance(fingerprint, Fingerprint):
            fp_features = fingerprint.features
            fingerprint = fingerprint.state
        else:
            fp_features = self.get_params('fingerprint').features

        if fingerprint is None:
            raise ValueError("No fingerprint to reorder by: pass a fingerprint "
                             "to order(), or create the presenter with an "
                             "initialized quail.Fingerprint, to use the '" +
                             strategy + "' strategy.")
        fingerprint = np.asarray(fingerprint, dtype=float).ravel()

        features = _resolve_features(egg, fp_features)
        if len(fingerprint) != len(features):
            raise ValueError('The fingerprint has ' + str(len(fingerprint)) +
                             ' values, but there are ' + str(len(features)) +
                             ' features: ' + str(features))

        dist_dict = compute_distances_dict(egg)

        if method=='stick':
            return order_stick(self, egg, dist_dict, strategy, fingerprint,
                               features=features)

        # one seed per candidate order, drawn from numpy's global generator,
        # so that results are reproducible and do not depend on `parallel`
        seeds = np.random.randint(0, 2**31 - 1, size=nperms)

        pres, rec, feature_dicts, dist_funcs = parse_egg(egg)

        if method=='permute':
            results = [rand_perm(pres, feature_dicts, dist_dict, dist_funcs,
                                 features=features, seed=seed)
                       for seed in seeds]
        elif method=='best_stick':
            results = _run_perms(stick_perm, seeds, parallel, self, egg,
                                 dist_dict, strategy, fingerprint, features)
        elif method=='best_choice':
            results = _run_perms(choice_perm, seeds, parallel, self, egg,
                                 dist_dict, fingerprint, features)

        weights = np.array([x[0] for x in results], dtype=float)
        orders = np.array([x[1] for x in results])

        # find the closest (or farthest)
        dists = cdist(np.array(fingerprint, ndmin=2), weights, distfun)
        if np.all(np.isnan(dists)):
            raise ValueError("Could not compare any candidate order to the "
                             "fingerprint using distfun=" + repr(distfun))
        if strategy=='stabilize':
            closest = orders[np.nanargmin(dists),:].astype(int).tolist()
        elif strategy=='destabilize':
            closest = orders[np.nanargmax(dists),:].astype(int).tolist()

        # return a re-sorted egg
        return Egg(pres=[list(pres[closest])], rec=[list(pres[closest])],
                   features=[list(feature_dicts[closest])],
                   dist_funcs=dist_funcs)

def _use_parallel(parallel, nperms):
    """Whether to compute `nperms` candidate orders in parallel processes"""
    if parallel is None:
        return nperms >= PARALLEL_MIN_PERMS
    return bool(parallel)

def _run_perms(func, seeds, parallel, *args):
    """Calls func(*args, seed) for each seed, serially or in parallel"""
    if _use_parallel(parallel, len(seeds)):
        return Parallel(n_jobs=multiprocessing.cpu_count())(
            delayed(func)(*args, seed) for seed in seeds)
    return [func(*args, seed) for seed in seeds]

def _resolve_features(egg, fp_features):
    """
    Names of the features the fingerprint's values refer to: those of the
    fingerprint if it has them, otherwise those of the egg (in order)
    """
    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
    egg_features = [f for f in feature_dicts[0] if f != 'item']
    if fp_features is None:
        return egg_features
    fp_features = list(fp_features)
    missing = [f for f in fp_features if f not in egg_features]
    if missing:
        warnings.warn('The fingerprint features ' + str(missing) + ' are not '
                      'features of the egg ' + str(egg_features) + '. Using '
                      'the features of the egg, in order, instead.')
        return egg_features
    return fp_features

def _sample(rng, counts):
    """
    Samples an index with probability proportional to counts (a 'stick' where
    index i takes up counts[i] units). Falls back to a uniform choice if the
    stick is empty.
    """
    counts = np.nan_to_num(np.asarray(counts, dtype=float), nan=0.0,
                           posinf=0.0, neginf=0.0)
    counts = np.floor(np.clip(counts, 0, None))
    total = counts.sum()
    if total <= 0:
        return int(rng.choice(len(counts)))
    return int(rng.choice(len(counts), p=counts / total))

def order_stick(presenter, egg, dist_dict, strategy, fingerprint,
                features=None, rng=None):
    """
    Reorders a list according to strategy
    """

    if rng is None:
        rng = np.random

    # parse egg
    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)

    # get params needed for list reordering
    if features is None:
        features = presenter.get_params('fingerprint').get_features()
    alpha = presenter.get_params('alpha')
    tau = presenter.get_params('tau')
    weights = np.asarray(fingerprint, dtype=float).ravel()

    # invert the weights if strategy is destabilize
    if strategy=='destabilize':
        weights = 1 - weights

    # a 'stick' of feature weights
    feature_stick = np.power(weights, alpha) * 100

    # start with a random item
    idx = int(rng.choice(len(pres), 1)[0])
    inds_used = [idx]

    # loop over the rest of the list
    for i in range(len(pres)-1):

        current_word = pres[inds_used[-1]]

        # sample a feature from the stick
        feature_sample = features[_sample(rng, feature_stick)]

        # indices left
        inds_left = [ind for ind in range(len(pres)) if ind not in inds_used]

        # distances from the current item to the remaining ones
        dists_left = np.array([float(np.squeeze(dist_dict[current_word][pres[ind]][feature_sample]))
                               for ind in inds_left])

        # normalize distances
        dists_left_max = np.max(dists_left)
        if dists_left_max>0:
            dists_left_norm = dists_left/dists_left_max
        else:
            dists_left_norm = dists_left

        # invert the distances to turn distance->similarity
        dists_left_inv = - dists_left_norm - np.min(-dists_left_norm) + .01

        # sample the next item from a 'stick' of similarities
        pick = _sample(rng, np.power(dists_left_inv, tau) * 100)
        inds_used.append(inds_left[pick])

    return Egg(pres=[list(pres[inds_used])], rec=[list(pres[inds_used])],
               features=[list(feature_dicts[inds_used])],
               dist_funcs=dist_funcs)

def order_choice(presenter, egg, dist_dict, fingerprint, features=None,
                 rng=None):
    """
    Reorders a list by iteratively sampling the next item according to the
    distance between the target fingerprint and the fingerprint of the list
    so far with that item added
    """

    if rng is None:
        rng = np.random

    # get tau
    tau = presenter.get_params('tau')

    # parse egg
    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)

    if features is None:
        features = presenter.get_params('fingerprint').features

    target = np.array(fingerprint, dtype=float, ndmin=2)

    # start with a random item
    idx = int(rng.choice(len(pres), 1)[0])
    inds_used = [idx]

    # loop over the rest of the list
    for i in range(len(pres)-1):

        # indices left
        inds_left = [ind for ind in range(len(pres)) if ind not in inds_used]

        # get weights if each item was added
        weights = np.zeros((len(inds_left), len(features)))
        for row, ind in enumerate(inds_left):
            candidate = inds_used + [ind]
            weights[row,:] = compute_feature_weights_dict(
                list(pres),
                list(pres[candidate]),
                list(feature_dicts[candidate]),
                dist_dict,
                features=features)

        # sample the next item from a 'stick' of distances to the target
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            dist = cdist(target, weights, 'correlation').ravel()
        pick = _sample(rng, dist * tau * 100)
        inds_used.append(inds_left[pick])

    return Egg(pres=[list(pres[inds_used])], rec=[list(pres[inds_used])],
               features=[list(feature_dicts[inds_used])],
               dist_funcs=dist_funcs)

# function to run 1 perm for the permutation list re-sorting method
def rand_perm(pres, features_list, dist_dict, dist_funcs, features=None,
              seed=None):

    rng = np.random.RandomState(seed)

    # shuffle inds
    idx = rng.permutation(len(pres))

    # shuffled pres
    pres_perm = list(pres[idx])

    # shuffled features
    features_perm = list(features_list[idx])

    # compute weights
    weights = compute_feature_weights_dict(pres_perm, pres_perm, features_perm,
                                           dist_dict, features=features)

    return weights, idx

def _weights_and_order(egg, regg, dist_dict, features):
    """Fingerprint of a reordered egg, and its order as indices into egg"""
    egg_pres = list(parse_egg(egg)[0])
    regg_pres, regg_rec, regg_features, regg_dist_funcs = parse_egg(regg)
    regg_pres = list(regg_pres)

    # get the order
    idx = [egg_pres.index(r) for r in regg_pres]

    # compute weights
    weights = compute_feature_weights_dict(regg_pres, regg_pres,
                                           list(regg_features), dist_dict,
                                           features=features)
    return weights, idx

def stick_perm(presenter, egg, dist_dict, strategy, fingerprint,
               features=None, seed=None):
    """Computes weights for one reordering using stick-breaking method"""

    rng = np.random.RandomState(seed)

    # reorder
    regg = order_stick(presenter, egg, dist_dict, strategy, fingerprint,
                       features=features, rng=rng)

    return _weights_and_order(egg, regg, dist_dict, features)

def choice_perm(presenter, egg, dist_dict, fingerprint, features=None,
                seed=None):
    """
    Reorder a list by iteratively selecting words that get closer to the
    target fingerprint
    """

    rng = np.random.RandomState(seed)

    # reorder
    regg = order_choice(presenter, egg, dist_dict, fingerprint,
                        features=features, rng=rng)

    return _weights_and_order(egg, regg, dist_dict, features)

def compute_distances_dict(egg):
    """ Creates a nested dict of distances """
    pres, rec, features, dist_funcs = parse_egg(egg)
    pres_list = list(pres)
    features_list = list(features)

    # initialize dist dict
    distances = {}

    # for each word in the list
    for idx1, item1 in enumerate(pres_list):

        distances[item1]={}

        # for each word in the list
        for idx2, item2 in enumerate(pres_list):

            distances[item1][item2]={}

            # for each feature in dist_funcs
            for feature in dist_funcs:
                distances[item1][item2][feature] = builtin_dist_funcs[dist_funcs[feature]](features_list[idx1][feature],features_list[idx2][feature])

    return distances

def compute_feature_weights_dict(pres_list, rec_list, feature_list, dist_dict,
                                 features=None):
    """
    Compute clustering scores along a set of feature dimensions

    Parameters
    ----------
    pres_list : list
        list of presented words
    rec_list : list
        list of recalled words
    feature_list : list
        list of feature dicts for presented words
    dist_dict : dict
        nested dict of distances: dist_dict[item1][item2][feature]
    features : list
        names of the features to score, in order. If None, every key of the
        first feature dict (other than 'item') is used.

    Returns
    ----------
    weights : list
        list of clustering scores for each feature dimension
    """

    # initialize the weights object for just this list
    weights = {}

    if features is not None:
        valid_features = list(features)
    else:
        valid_features = []
        if len(feature_list) > 0:
            for f in feature_list[0]:
                if f != 'item':
                     valid_features.append(f)

    for feature in valid_features:
        weights[feature] = []

    # return default list if there is not enough data to compute the fingerprint
    if len(rec_list) < 2:
        print('Not enough recalls to compute fingerprint, returning default fingerprint.. (everything is .5)')
        for feature in valid_features:
            weights[feature] = .5
        return [weights[key] for key in weights]

    # initialize past word list
    past_words = []

    # loop over words
    for i in range(len(rec_list)-1):

        # grab current word
        c = rec_list[i]

        # grab the next word
        n = rec_list[i + 1]

        # if both recalled words are in the encoding list and haven't been recalled before
        if (c in pres_list and n in pres_list) and (c not in past_words and n not in past_words):

            # for each feature
            for feature in valid_features:

                # distance between current and next word
                c_dist = dist_dict[c][n][feature]

                # filter dists removing the words that have already been recalled
                dists_filt = [dist_dict[c][j][feature] for j in dist_dict[c] if j not in past_words]

                # get indices
                avg_rank = np.mean(np.where(np.sort(dists_filt)[::-1] == c_dist)[0]+1)

                # compute the weight
                weights[feature].append(avg_rank / len(dists_filt))

            # keep track of what has been recalled already
            past_words.append(c)

    # average over the cluster scores for a particular dimension
    for feature in weights:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            weights[feature] = np.nanmean(weights[feature])

    return [weights[key] for key in weights]
