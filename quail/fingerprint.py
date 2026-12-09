#!/usr/bin/env python
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import warnings
from joblib import Parallel, delayed
import multiprocessing
from .egg import Egg
from .helpers import parse_egg, old_temporal_alias
from .analysis.analysis import _analyze_chunk
from .analysis.clustering import fingerprint_helper, _transition_score
from .distance import get_distance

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

        # 'Temporal' is accepted for 'temporal' (with a DeprecationWarning)
        features = old_temporal_alias(features, 'features')
        state = old_temporal_alias(state, 'state')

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
        """
        Returns the names of the features of the fingerprint

        Returns
        ----------
        features : list or None
            The feature names, in the order of the values in `state`.  None
            if the fingerprint was made without feature names and has not
            been computed from an egg yet.
        """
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
        sampling features in the 'stick' methods (a feature is sampled with
        probability proportional to score ** alpha * 100 rounded down to a
        whole number, but at least 1 if the score is above 0, so only a
        feature with a score of exactly 0 is never sampled); 'tau' (default 1), the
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

        # 'Temporal' is accepted for 'temporal' (with a DeprecationWarning)
        features = old_temporal_alias(features, 'features')
        if isinstance(features, str):
            features = [features]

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
            'random' puts the presented items in a random order (whatever
            the strategy).

        nperms : int
            Number of candidate orders. Used by the 'permute', 'best_stick'
            and 'best_choice' methods. (default: 2500)

        strategy : str or None
            The strategy to use to reorder the list.  This can be 'stabilize',
            'destabilize', 'random' or None.  If None, the self.strategy field
            will be used. (default: None)  With 'random' the presented items
            are put in a random order, whatever the method, and no
            fingerprint is needed.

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
            Egg re-sorted to match fingerprint: its presented items are the
            items of `egg` in the new order, with their features, and its
            recalled items are the same items in the same order (the recalls
            of `egg` are not used)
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
            # the presented items in a random order; as for the other
            # strategies, the recalls of the returned egg are the presented
            # items in their new order
            pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
            shuffled = np.random.permutation(len(pres)).tolist()
            return Egg(pres=[list(pres[shuffled])], rec=[list(pres[shuffled])],
                       features=[list(feature_dicts[shuffled])],
                       dist_funcs=dist_funcs)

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
            results = _run_perms(_stick_candidate, seeds, parallel, pres,
                                 dist_dict, strategy, fingerprint, features,
                                 self.get_params('alpha'),
                                 self.get_params('tau'))
        elif method=='best_choice':
            results = _run_perms(_choice_candidate, seeds, parallel, pres,
                                 feature_dicts, dist_dict, fingerprint,
                                 features, self.get_params('tau'))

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
    # (a fingerprint whose features were set by hand may still use the old
    # name 'Temporal' of the serial position feature)
    fp_features = old_temporal_alias(list(fp_features), 'the fingerprint features')
    missing = [f for f in fp_features if f not in egg_features]
    if missing:
        warnings.warn('The fingerprint features ' + str(missing) + ' are not '
                      'features of the egg ' + str(egg_features) + '. Using '
                      'the features of the egg, in order, instead.')
        return egg_features
    return fp_features

def _sample(rng, counts):
    """
    Draws one index with probability proportional to its weight: the draw of
    the 'stick breaking' methods.

    A 'stick' is a line cut into pieces, one per index; picking a point on
    the stick uniformly at random picks index i with probability
    (length of piece i) / (length of the stick). quail used to build the
    stick as a list holding index i int(counts[i]) times and pick one element
    of that list uniformly. That is a draw from the categorical distribution
    with p[i] = floor(counts[i]) / sum(floor(counts)), which is what
    rng.choice(n, p=p) draws, without building the list.

    Parameters
    ----------
    rng : np.random.RandomState (or the np.random module)
        Source of random numbers. Exactly one draw is made.

    counts : array-like
        Weights, one per index. They need not sum to 1 (they are normalized).
        A weight is rounded down to a whole number of units, as a piece of the
        old stick was, so a weight below 1 counts as 0 (the callers scale
        their weights by 100). A weight that is not a positive finite number
        (NaN, infinite, zero or negative) counts as 0: that index is never
        drawn. If no index has a positive weight the draw is uniform over all
        indices, so a reordering can always continue.

    Returns
    ----------
    index : int
        The index drawn, between 0 and len(counts) - 1

    Raises
    ----------
    ValueError
        If counts is empty
    """
    counts = np.asarray(counts, dtype=float).ravel()
    if counts.size == 0:
        raise ValueError('Cannot sample from an empty set of weights')
    counts = np.nan_to_num(counts, nan=0.0, posinf=0.0, neginf=0.0)
    counts = np.floor(np.clip(counts, 0, None))
    total = counts.sum()
    if total <= 0:
        return int(rng.choice(len(counts)))
    return int(rng.choice(len(counts), p=counts / total))

def _whole_units(weights):
    """
    Feature weights as whole units of the 'stick' (see _sample), without
    losing a feature

    _sample rounds weights down to whole units, so a weight between 0 and 1
    would count as 0 and its feature would never be drawn: with the default
    alpha of 4, that is every feature with a clustering score below about
    0.32 (0.3 ** 4 * 100 = 0.81).  Here weights are rounded down as before,
    except that a weight above 0 is at least one unit.  A feature is
    therefore left out only if its weight is exactly 0 (or not a positive
    finite number).  Weights of 1 or more are not changed.
    """
    weights = np.asarray(weights, dtype=float)
    small = np.isfinite(weights) & (weights > 0) & (weights < 1)
    return np.where(small, 1.0, weights)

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

    inds_used = _stick_indices(pres, dist_dict, strategy, fingerprint,
                               features, presenter.get_params('alpha'),
                               presenter.get_params('tau'), rng)

    return Egg(pres=[list(pres[inds_used])], rec=[list(pres[inds_used])],
               features=[list(feature_dicts[inds_used])],
               dist_funcs=dist_funcs)

def _stick_indices(pres, dist_dict, strategy, fingerprint, features, alpha,
                   tau, rng):
    """
    The 'stick' order of a list, as indices into pres (the presented items)
    """

    weights = np.asarray(fingerprint, dtype=float).ravel()

    # invert the weights if strategy is destabilize
    if strategy=='destabilize':
        weights = 1 - weights

    # a 'stick' of feature weights
    feature_stick = _whole_units(np.power(weights, alpha) * 100)

    # distances as arrays, if dist_dict comes from compute_distances_dict
    position = _positions(dist_dict, pres)

    # start with a random item
    idx = int(rng.choice(len(pres), 1)[0])
    inds_used = [idx]
    used = set(inds_used)

    # loop over the rest of the list
    for i in range(len(pres)-1):

        # sample a feature from the stick
        feature_sample = features[_sample(rng, feature_stick)]

        # indices left
        inds_left = [ind for ind in range(len(pres)) if ind not in used]

        # distances from the current item to the remaining ones
        if position is not None:
            dists_left = dist_dict.matrix(feature_sample)[
                position[inds_used[-1]], position[inds_left]]
        else:
            current_word = pres[inds_used[-1]]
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
        used.add(inds_left[pick])

    return inds_used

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

    inds_used = _choice_indices(pres, feature_dicts, dist_dict, fingerprint,
                                features, tau, rng)

    return Egg(pres=[list(pres[inds_used])], rec=[list(pres[inds_used])],
               features=[list(feature_dicts[inds_used])],
               dist_funcs=dist_funcs)

def _choice_indices(pres, feature_dicts, dist_dict, fingerprint, features,
                    tau, rng):
    """
    The 'choice' order of a list, as indices into pres (the presented items)
    """

    target = np.array(fingerprint, dtype=float, ndmin=2)
    pres_list = list(pres)

    # start with a random item
    idx = int(rng.choice(len(pres), 1)[0])
    inds_used = [idx]
    used = set(inds_used)

    # loop over the rest of the list
    for i in range(len(pres)-1):

        # indices left
        inds_left = [ind for ind in range(len(pres)) if ind not in used]

        # get weights if each item was added
        weights = np.zeros((len(inds_left), len(features)))
        for row, ind in enumerate(inds_left):
            candidate = inds_used + [ind]
            weights[row,:] = compute_feature_weights_dict(
                pres_list,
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
        used.add(inds_left[pick])

    return inds_used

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

def _weights_and_order(pres, inds_used, dist_dict, features, feature_dicts=None):
    """
    Fingerprint of the list pres reordered by inds_used, and the order as
    indices into pres (an item that is presented twice is given the index of
    its first presentation)
    """
    first = {}
    for i, item in enumerate(pres):
        first.setdefault(item, i)
    reordered = list(pres[inds_used])
    idx = [first[item] for item in reordered]

    # compute weights
    weights = compute_feature_weights_dict(
        reordered, reordered,
        [] if feature_dicts is None else list(feature_dicts[inds_used]),
        dist_dict, features=features)
    return weights, idx

def _stick_candidate(pres, dist_dict, strategy, fingerprint, features, alpha,
                     tau, seed):
    """One 'stick' reordering of the items pres: its fingerprint and order"""
    rng = np.random.RandomState(seed)
    inds_used = _stick_indices(pres, dist_dict, strategy, fingerprint,
                               features, alpha, tau, rng)
    return _weights_and_order(pres, inds_used, dist_dict, features)

def _choice_candidate(pres, feature_dicts, dist_dict, fingerprint, features,
                      tau, seed):
    """One 'choice' reordering of the items pres: its fingerprint and order"""
    rng = np.random.RandomState(seed)
    inds_used = _choice_indices(pres, feature_dicts, dist_dict, fingerprint,
                                features, tau, rng)
    return _weights_and_order(pres, inds_used, dist_dict, features,
                              feature_dicts)

def stick_perm(presenter, egg, dist_dict, strategy, fingerprint,
               features=None, seed=None):
    """Computes weights for one reordering using stick-breaking method"""

    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
    if features is None:
        features = presenter.get_params('fingerprint').get_features()

    return _stick_candidate(pres, dist_dict, strategy, fingerprint, features,
                            presenter.get_params('alpha'),
                            presenter.get_params('tau'), seed)

def choice_perm(presenter, egg, dist_dict, fingerprint, features=None,
                seed=None):
    """
    Reorder a list by iteratively selecting words that get closer to the
    target fingerprint
    """

    pres, rec, feature_dicts, dist_funcs = parse_egg(egg)
    if features is None:
        features = presenter.get_params('fingerprint').features

    return _choice_candidate(pres, feature_dicts, dist_dict, fingerprint,
                             features, presenter.get_params('tau'), seed)

class _DistanceDict(dict):
    """
    The nested dict of distances made by compute_distances_dict
    (distances[item1][item2][feature]), which also holds the same distances
    as one items x items array per feature, so that the reordering methods
    can look up many distances at once.
    """

    def _build(self, features):
        self._index = {item: i for i, item in enumerate(self)}
        self._matrices = {}
        self._stacks = {}
        items = list(self)
        for feature in features:
            self._matrices[feature] = np.array(
                [[float(self[item1][item2][feature]) for item2 in items]
                 for item1 in items], dtype=float).reshape(len(items), len(items))

    def matrix(self, feature):
        """items x items distances along one feature"""
        return self._matrices[feature]

    def stack(self, features):
        """features x items x items distances"""
        key = tuple(features)
        if key not in self._stacks:
            self._stacks[key] = np.array([self._matrices[f] for f in key])
        return self._stacks[key]

def _positions(dist_dict, pres):
    """
    Position of each presented item in the arrays of a _DistanceDict; None if
    dist_dict is a plain dict (or does not hold all of the items)
    """
    if not isinstance(dist_dict, _DistanceDict):
        return None
    try:
        return np.array([dist_dict._index[item] for item in pres], dtype=int)
    except (KeyError, TypeError):
        return None

def compute_distances_dict(egg):
    """ Creates a nested dict of distances """
    pres, rec, features, dist_funcs = parse_egg(egg)
    pres_list = list(pres)
    features_list = list(features)

    # initialize dist dict
    distances = _DistanceDict()

    # for each word in the list
    for idx1, item1 in enumerate(pres_list):

        distances[item1]={}

        # for each word in the list
        for idx2, item2 in enumerate(pres_list):

            distances[item1][item2]={}

            # for each feature in dist_funcs
            for feature in dist_funcs:
                distances[item1][item2][feature] = get_distance(dist_funcs[feature])(features_list[idx1][feature],features_list[idx2][feature])

    # the same distances as arrays (see _DistanceDict)
    try:
        distances._build(list(dist_funcs))
    except (TypeError, ValueError):
        return dict(distances)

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

    # distances from compute_distances_dict are also held as arrays: score
    # every transition and feature at once
    if isinstance(dist_dict, _DistanceDict) and len(weights) == len(valid_features):
        fast = _feature_weights_arrays(pres_list, rec_list, dist_dict, valid_features)
        if fast is not None:
            return fast

    # initialize past word list
    past_words = []

    # loop over words
    for i in range(len(rec_list)-1):

        # grab current word
        c = rec_list[i]

        # grab the next word
        n = rec_list[i + 1]

        # if both recalled words are in the encoding list and haven't been recalled before
        if (c in pres_list and n in pres_list) and (c not in past_words and n not in past_words) and c != n:

            # for each feature
            for feature in valid_features:

                # distance between current and next word
                c_dist = dist_dict[c][n][feature]

                # the candidates: the words not recalled yet (the current
                # word is recalled, so it is not one of them)
                dists_filt = [dist_dict[c][j][feature] for j in dist_dict[c]
                              if j not in past_words and j != c]

                # the candidates tied with the next word, sorted in
                # descending order (missing distances first): the ones
                # before them are farther away
                tied = np.where(np.sort(dists_filt)[::-1] == c_dist)[0]

                # compute the weight: the percentile rank of the next word's
                # distance (quail.analysis.clustering._transition_score);
                # NaN with a single candidate, left out of the average
                if len(tied) == 0:
                    weights[feature].append(np.nan)  # the distance is missing
                else:
                    weights[feature].append(float(_transition_score(
                        int(tied[0]), len(tied), len(dists_filt))))

            # keep track of what has been recalled already
            past_words.append(c)

        elif c == n and c in pres_list and c not in past_words:
            # an immediate repeat is not scored (no choice was made), but
            # the word has been recalled
            past_words.append(c)

    # average over the cluster scores for a particular dimension
    for feature in weights:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            weights[feature] = np.nanmean(weights[feature])

    return [weights[key] for key in weights]

def _feature_weights_arrays(pres_list, rec_list, dist_dict, features):
    """
    The clustering scores of compute_feature_weights_dict, computed from the
    arrays of a _DistanceDict. Returns None if they cannot be used (an item
    or a feature without distances); the scores are otherwise the same, to
    the last bit, as those of the loop in compute_feature_weights_dict.
    """
    try:
        dists = dist_dict.stack(features)            # features x items x items
        presented = set(pres_list)
        index = dist_dict._index
        recalls = [index[item] if item in presented else -1 for item in rec_list]
    except (KeyError, TypeError):
        return None

    # the transitions that are scored: both items presented and not yet
    # recalled; `past` holds the first items of the transitions scored so far
    past = np.zeros(dists.shape[1], dtype=bool)
    current, following, pasts = [], [], []
    for c, n in zip(recalls[:-1], recalls[1:]):
        if c >= 0 and n >= 0 and c != n and not past[c] and not past[n]:
            current.append(c)
            following.append(n)
            past[c] = True    # the current item is not a candidate
            pasts.append(past.copy())
        elif c >= 0 and c == n:
            past[c] = True    # an immediate repeat: not scored, but recalled

    if len(current) == 0:
        return [np.float64(np.nan) for feature in features]

    left = ~np.array(pasts)                           # transitions x items
    d = dists[:, current, :]                          # features x transitions x items
    target = dists[:, current, following][:, :, None]
    n_greater = ((d > target) & left).sum(axis=2)
    n_equal = ((d == target) & left).sum(axis=2)
    # sorted in descending order, missing distances come first
    n_missing = (np.isnan(d) & left).sum(axis=2)
    n_left = left.sum(axis=1)
    ranks = _transition_score(n_missing + n_greater, n_equal, n_left)
    ranks[n_equal == 0] = np.nan                      # the distance is missing

    # np.nanmean of each feature's ranks: missing ranks count as 0 in the sum,
    # which is taken along each (contiguous) row, as for a single feature
    missing = np.isnan(ranks)
    totals = np.add.reduce(np.ascontiguousarray(np.where(missing, 0.0, ranks)), axis=1)
    counts = (~missing).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return list(totals / counts)
