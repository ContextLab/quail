#!/usr/bin/env python
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from ..helpers import (is_nested_group, chunk_egg, expand_listgroup,
                       old_temporal_alias)
from ..distance import feature_distances
from .accuracy import accuracy_helper
from .spc import spc_helper
from .pnr import pnr_helper
from .lagcrp import lagcrp_helper
from .clustering import fingerprint_helper
from .irt import irt_helper, lagcrl_helper
from .custom import custom_helper
from .smooth import check_similarity, SMOOTH_ANALYSES
from .naturalistic import (precision_helper, distinctiveness_helper,
                           vector_features)

analyses = {
    'accuracy' : accuracy_helper,
    'spc' : spc_helper,
    'pfr' : pnr_helper,
    'pnr' : pnr_helper,
    'lagcrp' : lagcrp_helper,
    'fingerprint' : fingerprint_helper,
    'temporal' : fingerprint_helper,
    'irt' : irt_helper,
    'lagcrl' : lagcrl_helper,
    'precision' : precision_helper,
    'distinctiveness' : distinctiveness_helper,
    'custom' : custom_helper
}

# analyses that map recalled onto presented items with a recall matrix
RECMAT_ANALYSES = ['accuracy', 'spc', 'pfr', 'pnr', 'lagcrp']

# main analysis function
def analyze(egg, subjgroup=None, listgroup=None, subjname=None,
            listname=None, analysis=None, position=0, permute=False,
            n_perms=1000, parallel=False, match='exact',
            distance=None, features=None, ts=None, n_jobs=-1,
            irt_from='onset', posgroup=None, analysis_function=None,
            similarity=None, tau=None, **kwargs):
    """
    General analysis function that groups data by subject/list number and performs analysis.

    Parameters
    ----------
    egg : Egg data object, or list of Eggs
        The data to be analyzed.  For a list of eggs the result is a list
        with one entry per egg (see Returns).

    subjgroup : list of strings or ints
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects.  Subjects with the same label
        are analyzed together; subjects labeled None (or NaN) belong to no
        group and are left out.  If None (default), the egg's subjgroup is
        used; if that is not set either, every subject is its own group.

    subjname : string
        Name of the subject grouping variable.  If None (default), the egg's
        subjname is used ('Subject' unless it was changed).

    listgroup : list of strings or ints, list of such lists, or dict
        String/int variables indicating how to group over list.  Either one
        label per list, shared by all subjects (e.g. [1, 1, 2, 2]), or one
        such list of labels per subject (e.g. [[1, 1, 2, 2], [2, 2, 1, 1]]).
        Lists with the same label are averaged.  None (or NaN) marks a list
        that belongs to no group: such lists are left out of the results (the
        datasets of quail.datasets label this way the empty lists that pad
        subjects with fewer lists).  If None (default), the
        egg's listgroup is used; if that is not set either, every list is
        its own group.  When subjects are grouped with subjgroup, the
        subjects of one group must share the same list labels.

        For counterbalanced designs the per-subject labels can be given as
        a dictionary with the keys 'cbs' (the list labels of each
        counterbalancing order) and 'subj_cb' (for each subject, the number
        of the order that subject got, counted from 0), e.g.
        {'cbs': [['random']*4 + ['forward']*4, ['forward']*4 + ['random']*4],
        'subj_cb': [0, 1, 1, 0]}.

    listname : string
        Name of the list grouping variable.  If None (default), the egg's
        listname is used ('List' unless it was changed).

    analysis : string, callable, or list of these
        This is the analysis you want to run.  Can be accuracy, spc, pfr,
        pnr, lagcrp, temporal, fingerprint, irt, lagcrl, precision,
        distinctiveness or custom.  A list of analyses gives a list of
        results (see Returns).

        A function (or 'custom' together with analysis_function) runs your
        own analysis: the function is called once per list with an Egg
        holding that one list of one subject, followed by any extra keyword
        arguments given to analyze.  It must return a number or a
        one-dimensional sequence of numbers of the same length for every
        list.  The results are averaged over the lists of each list group
        and subject group (skipping NaN), like those of the other analyses.

        'precision' and 'distinctiveness' are for eggs whose presented and
        recalled items carry a vector feature (e.g. the topic vectors of
        quail.load_example_data('naturalistic')), and follow Heusser,
        Fitzpatrick & Manning (2021, Nature Human Behaviour).  Each recalled
        item is correlated with every presented item.  Precision is the
        mean over recalled items of the highest correlation (averaged with
        Fisher's z transformation); distinctiveness is the mean over
        recalled items of the highest correlation after z-scoring each
        recalled item's correlations across the presented items.  The
        result has one column per feature.

        The last two need an egg with recall times (rec_onsets) and give
        times in seconds.  'irt' is the inter-response time by output
        transition: column k (1, 2, ...) is the time between the k-th and
        the (k+1)-th response of a list.  All responses count, including
        repeated recalls and recalls of items that were not presented,
        because it is a measure of output timing.  'lagcrl' is the
        conditional response latency: the mean inter-response time of
        transitions as a function of lag, with the columns of lagcrp (one
        per lag) and the same rule for which transitions count (both recalls
        are list items not recalled before).  In both, a value is NaN where
        there is no such transition, and lists are averaged skipping NaN.

    position : int
        Optional argument for pnr analysis.  Defines encoding position of item
        to run pnr.  Default is 0, and it is zero indexed

    permute : bool
        Optional argument for fingerprint/temporal cluster analyses. Determines
        whether to correct clustering scores by shuffling recall order for each list
        to create a distribution of clustering scores (for each feature). The
        "corrected" clustering score is the proportion of clustering scores in
        that random distribution that were lower than the clustering score for
        the observed recall sequence. Default is False.

    n_perms : int
        Optional argument for fingerprint/temporal cluster analyses. Number of
        permutations to run for "corrected" clustering scores. Default is 1000 (
        per recall list).

    parallel : bool
        If True, the computation is spread over processes with joblib (this
        can help speed up the permutation tests in the clustering
        calculations).  If False (default), everything runs serially in the
        current process.  The result does not depend on this setting.

    match : str (exact, best or smooth)
        Matching approach to compute recall matrix.  If exact, the presented and
        recalled items must be identical (default).  If best, the recalled item
        that is most similar to the presented items will be selected.

        If smooth, every recalled item matches every presented item of its
        list, in proportion to how similar the two are.  For one list this
        is a matrix of weights W (recalled items x presented items):
        the similarity of the r-th recalled item and the p-th presented
        item along each feature (see `similarity`), with negative
        similarities set to zero, averaged over the features (as 'best'
        matching averages them) and normalized so that the weights of a
        recalled item sum to 1 over the presented items of its list.  A
        recalled item that is not similar to any presented item (all
        similarities zero, negative or undefined) has the weight 0
        everywhere and contributes nothing, like an intrusion in exact
        matching.  The analyses are the weighted versions of the exact
        ones:

        - spc: the value for presentation position p is the expected
          recall of that item, min(1, sum_r W[r, p]) (capped so that an
          item does not count more than once, as for a repeated recall
          in exact matching)
        - accuracy: the mean of that expected recall over the presented
          items of the list (or over each group of positions with
          posgroup)
        - pfr, pnr: the probability that the n-th recall is the item
          presented at position p is W[n, p]
        - lagcrp: each pair of successive recalls (r, r + 1) counts as a
          transition from p to q with a weight proportional to
          W[r, p] * W[r + 1, q], reduced by the mass of p and of q that
          was recalled earlier in the list; the denominator is the
          weighted count of the transitions that were possible (the
          exact formulas are in the docstring of
          quail.analysis.lagcrp.lagcrp_helper)

        When every recalled item has the weight 1 on one presented item
        (W is one-hot), each of these equals the result of exact
        matching.  Smooth matching is available for these five analyses
        only: for the fingerprint, temporal, precision, distinctiveness
        and custom analyses match='smooth' raises a ValueError, and the
        irt and lagcrl analyses accept only match='exact'.

    distance : None, str, callable or dict
        The distance function(s) used to compare items along their
        features: in the fingerprint and temporal analyses, in the
        precision and distinctiveness analyses, and for 'best' and 'smooth'
        matching in the other analyses (for 'smooth' it sets the default
        similarity and is the distance of the 'exp' similarity; see
        `similarity`).  None (default): each feature is
        compared with the egg's own distance function for it
        (egg.dist_funcs).  A single distance: it is used for all features.
        A dictionary feature -> distance: it replaces the egg's distance
        function for those features only.  A distance is the name of one of
        quail's distance functions ('match', 'euclidean', 'correlation'),
        the name of a metric of scipy.spatial.distance.cdist, or a function
        f(a, b) that returns a number (see quail.distance.get_distance).
        For the precision and distinctiveness analyses None means
        'correlation'.

    features : str or list of str
        Feature(s) to use: the features to compute clustering for
        (fingerprint analysis), or the features used to compare presented
        and recalled items ('best' and 'smooth' matching in the other
        analyses).  Default is all features of the egg.  For 'best' and
        'smooth' matching in the accuracy, spc, pfr, pnr and lagcrp
        analyses the egg must then have a feature other than 'temporal'
        (the serial position quail adds): otherwise a ValueError is raised.

    ts : int
        Optional argument for the lagcrp and lagcrl analyses: the largest
        absolute lag to return, so that the result has one column per lag from -ts to ts
        (the column for lag 0 is NaN).  Must be between 1 and the list
        length.  Default (None) is the list length.

    n_jobs : int
        Number of parallel jobs when parallel=True. Default is -1 (all cores).

    irt_from : str ('onset' or 'offset')
        Optional argument for the irt and lagcrl analyses: how the
        inter-response time is measured.  If 'onset' (default), from the
        onset of one response to the onset of the next.  If 'offset', from
        the offset (end) of one response to the onset of the next, i.e. the
        silent gap between them; the egg must then have recall offset times
        (rec_offsets).  For these two analyses match must be 'exact'.

    posgroup : list of strings or ints
        Optional argument for the accuracy analysis: one label per
        presentation position (its length must be the list length).
        Accuracy is then computed separately for each group of positions,
        e.g. posgroup=['start']*3 + ['middle']*10 + ['end']*3 gives the
        columns 'start', 'middle' and 'end' (in order of first appearance):
        the proportion of the items presented at those positions that was
        recalled.  Only the presented items are restricted; all recalls of
        the list count.

    analysis_function : callable
        The function to run for analysis='custom' (the same as passing the
        function as analysis).

    similarity : None, str or callable
        The similarity metric of 'smooth' matching (only valid with
        match='smooth'):

        - 'correlation': the Pearson correlation of the two feature vectors
        - 'cosine': the cosine of the angle between the two feature vectors
        - 'exp': exp(-tau * distance), where the distance is the one that
          `distance` (or egg.dist_funcs) gives for the feature
          ('euclidean' if neither gives one)
        - a function f(a, b), where a holds the feature values of the
          recalled items and b those of the presented items of one list
          (arrays with one row per item); it must return the array of
          similarities of shape (len(a), len(b))

        None (default): the similarity is derived, for each feature, from
        the distance in effect for that feature (`distance` if given,
        otherwise the egg's dist_funcs entry, as for 'best' matching): the
        'correlation' distance gives 'correlation', the 'cosine' distance
        gives 'cosine', and any other distance (a name or a function)
        gives 'exp'.  A similarity given here is used for all features.
        'correlation' and 'cosine' compare vectors of numbers: asking for
        one by name with a feature of single numbers or text raises a
        ValueError.

    tau : None or float
        The rate of the 'exp' similarity, exp(-tau * distance): the larger
        tau, the faster the weight falls with distance, and the closer
        smooth matching is to 'best' matching.  None (default): scaled to
        the data, tau = 30 / m, where m is the median distance between the
        recalled and the presented items of the list on the feature (all
        recalled x presented pairs with a value; computed per list and per
        feature): of two presented items whose distances differ by a
        tenth of m, the nearer gets exp(3), about 20 times, the weight of
        the farther, and the result does not depend on the units of the
        feature.  If m is 0, the median of the positive
        distances is used; if all the distances are 0, the weights of that
        feature are uniform.  A positive number is used as given.  tau is
        used only by the 'exp' similarity: a number given with
        similarity='correlation', 'cosine' or a function raises a
        ValueError, as does a number given without match='smooth'.

    **kwargs
        Extra keyword arguments for a custom analysis function.  Not
        accepted for the other analyses.

    Returns
    ----------
    result : quail.FriedEgg, or list
        Class instance containing the analysis results.  If egg is a list
        of eggs or analysis is a list of analyses, a list of results in the
        same order; if both are lists, a list with one entry per egg, each
        a list with one result per analysis.

    """
    # quail.analyze(egg, 'spc'): the second positional argument is subjgroup
    # (kept for backward compatibility), but a subject grouping is always
    # a list, so a string or a function there can only be the analysis
    if analysis is None and (isinstance(subjgroup, str) or callable(subjgroup)):
        analysis, subjgroup = subjgroup, None

    if isinstance(egg, (list, tuple)) or isinstance(analysis, (list, tuple)):
        args = dict(subjgroup=subjgroup, listgroup=listgroup,
                    subjname=subjname, listname=listname, position=position,
                    permute=permute, n_perms=n_perms, parallel=parallel,
                    match=match, distance=distance, features=features, ts=ts,
                    n_jobs=n_jobs, irt_from=irt_from, posgroup=posgroup,
                    analysis_function=analysis_function,
                    similarity=similarity, tau=tau, **kwargs)
        if isinstance(egg, (list, tuple)):
            return [analyze(e, analysis=analysis, **args) for e in egg]
        return [analyze(egg, analysis=a, **args) for a in analysis]

    if analysis is None:
        raise ValueError('You must pass an analysis type.')

    # 'Temporal', the name of the serial position feature in development
    # versions of quail 0.3.0, is accepted for 'temporal' (with a warning)
    features = old_temporal_alias(features, 'features')
    distance = old_temporal_alias(distance, 'distance')
    if isinstance(getattr(egg, 'dist_funcs', None), dict):
        named = old_temporal_alias(egg.dist_funcs, 'egg.dist_funcs')
        if named is not egg.dist_funcs:
            egg.dist_funcs = named

    if callable(analysis):
        if analysis_function is not None and analysis_function is not analysis:
            raise ValueError('Pass the custom analysis function once: either '
                             'as analysis or as analysis_function')
        analysis, analysis_function = 'custom', analysis

    if analysis not in analyses.keys():
        raise ValueError('Analysis not recognized. Choose one of the following: '
                        'accuracy, spc, pfr, pnr, lagcrp, fingerprint, '
                        'temporal, irt, lagcrl, precision, distinctiveness, '
                        'custom (or pass a function)')

    if analysis == 'custom':
        if not callable(analysis_function):
            raise ValueError("analysis='custom' needs analysis_function: a "
                             "function that takes an Egg holding one list")
    else:
        if analysis_function is not None:
            raise ValueError("analysis_function is only used with "
                             "analysis='custom', got analysis=%r" % (analysis,))
        if kwargs:
            raise TypeError('analyze() got unexpected keyword argument(s): '
                            + ', '.join(sorted(kwargs)))

    if match == 'smooth':
        if analysis not in SMOOTH_ANALYSES and analysis not in ('irt', 'lagcrl'):
            # irt and lagcrl raise their own error for any match but 'exact'
            raise ValueError(
                "match='smooth' is defined for the accuracy, spc, pfr, pnr "
                "and lagcrp analyses, not for %r. Use match='exact'%s."
                % (analysis, " or match='best'"
                   if analysis in ('fingerprint', 'temporal') else ''))
        check_similarity(similarity, tau)
    elif similarity is not None:
        raise ValueError("similarity is only used with match='smooth', got "
                         "match=%r" % (match,))
    elif tau is not None:
        raise ValueError("tau is only used with match='smooth', got "
                         "match=%r" % (match,))

    if posgroup is not None:
        if analysis != 'accuracy':
            raise NotImplementedError("posgroup is only supported for the "
                                      "'accuracy' analysis, got %r" % (analysis,))
        posgroup = list(posgroup)
        if len(posgroup) != egg.list_length:
            raise ValueError('posgroup must have one label per presentation '
                             'position (%d), got %d'
                             % (egg.list_length, len(posgroup)))

    from ..egg import FriedEgg

    # an argument passed here takes precedence over the value stored in the egg
    def resolve(value, attr, default=None):
        if _is_unset(value):
            value = getattr(egg, attr, None)
        if isinstance(value, bytes):
            # eggs saved by old versions store the names as bytes
            value = value.decode()
        return default if _is_unset(value) else value

    subjgroup = resolve(subjgroup, 'subjgroup')
    listgroup = resolve(listgroup, 'listgroup')
    subjname = resolve(subjname, 'subjname', 'Subject')
    listname = resolve(listname, 'listname', 'List')
    listgroup = expand_listgroup(listgroup, len(egg.pres.index.levels[0]),
                                 len(egg.pres.index.levels[1]))

    natural = analysis in ['precision', 'distinctiveness']
    if natural:
        if features is None:
            features = vector_features(egg)
        elif isinstance(features, (str, bytes)):
            features = [features]
        if distance is None:
            distance = 'correlation'
    elif features is None:
        features = egg.feature_names
        if (match in ('best', 'smooth') and analysis in RECMAT_ANALYSES
                and not [f for f in features if f != 'temporal']):
            raise ValueError(
                "match=%r compares recalled and presented items along "
                "their features, but this egg has no features other than "
                "the serial position quail adds ('temporal'), which says "
                "nothing about which presented item a recalled item is. "
                "Use match='exact', or give the items features."
                % (match,))

    # checks the distance(s); what each feature uses is worked out per chunk
    feature_distances(getattr(egg, 'dist_funcs', None), distance)

    opts = {
        'subjgroup' : subjgroup,
        'listgroup' : listgroup,
        'subjname' : subjname,
        'listname' : listname,
        'parallel' : parallel,
        'n_jobs' : n_jobs,
        'match' : match,
        'distance' : distance,
        'features' : features,
        'analysis_type' : analysis,
        'analysis' : analyses[analysis]
    }

    if match == 'smooth' and analysis in SMOOTH_ANALYSES:
        opts.update({'similarity' : similarity, 'tau' : tau})
    if analysis == 'pfr':
        opts.update({'position' : 0})
    elif analysis == 'pnr':
        opts.update({'position' : position})
    if analysis == 'temporal':
        opts.update({'features' : ['temporal']})
    if analysis in ['temporal', 'fingerprint']:
        opts.update({'permute' : permute, 'n_perms' : n_perms})
    if analysis in ['lagcrp', 'lagcrl']:
        opts.update({'ts' : ts})
    if analysis in ['irt', 'lagcrl']:
        opts.update({'irt_from' : irt_from})
    if analysis == 'irt':
        # the same columns for every chunk of the egg
        opts.update({'n_transitions' : max(egg.rec.shape[1] - 1, 0)})
    if posgroup is not None:
        opts.update({'posgroup' : posgroup,
                     'columns' : list(dict.fromkeys(posgroup))})
    if natural:
        opts.update({'columns' : list(features)})
    meta = None
    if analysis == 'custom':
        opts.update({'analysis_function' : analysis_function,
                     'function_kwargs' : kwargs})
        meta = {'analysis_function' : getattr(analysis_function, '__name__',
                                              repr(analysis_function))}

    return FriedEgg(data=_analyze_chunk(egg, **opts), analysis=analysis,
                    list_length=egg.list_length, n_lists=egg.n_lists,
                    n_subjects=egg.n_subjects, position=position, meta=meta)

def _is_unset(value):
    """True for None and for an empty grouping list"""
    if value is None:
        return True
    if isinstance(value, (str, bytes)):
        return False
    try:
        return len(value) == 0
    except TypeError:
        return False

def _is_missing_label(label):
    """True for None and NaN labels"""
    return label is None or (isinstance(label, float) and np.isnan(label))

def _group_members(labels, values, skip_missing=False):
    """Maps each label (in order of first appearance) to the values carrying it

    With skip_missing, values labeled None or NaN belong to no group.
    """
    members = {}
    for label, value in zip(labels, values):
        if skip_missing and _is_missing_label(label):
            continue
        members.setdefault(label, []).append(value)
    return members

def _run_chunk(analysis, egg, kwargs):
    """Runs one analysis on one chunk of data (module level, so joblib can pickle it)"""
    return analysis(egg, **kwargs)

def _analyze_chunk(data, subjgroup=None, subjname='Subject', listgroup=None,
                   listname='List', analysis=None, analysis_type=None,
                   pass_features=False, features=None, parallel=False,
                   n_jobs=-1, columns=None, **kwargs):
    """
    Private function that groups data by subject/list number and performs
    analysis for a chunk of data.

    Parameters
    ----------
    data : Egg data object
        The data to be analyzed

    subjgroup : list of strings or ints
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects

    subjname : string
        Name of the subject grouping variable

    listgroup : list of strings or ints, or list (subjects) of such lists
        String/int variables indicating how to group over list.  Must be
        the length of the number of lists (flat form), or hold one such list
        per subject (nested form)

    listname : string
        Name of the list grouping variable

    analysis : function
        This function analyzes data and returns it.

    pass_features : bool
        Logical indicating whether the analyses uses the features field of the
        Egg

    parallel : bool
        If True, chunks are analyzed in parallel with joblib (or, when there
        is a single chunk, the lists inside it for the clustering analyses).
        If False, everything runs serially.

    n_jobs : int
        Number of joblib jobs when parallel=True

    Returns
    ----------
    analyzed_data : Pandas DataFrame
        DataFrame containing the analysis results

    """
    subjects = data.pres.index.levels[0].values.tolist()
    lists = data.pres.index.levels[1].values.tolist()

    # subject groups: label -> subjects
    if _is_unset(subjgroup):
        subjgroup = subjects
    subjgroup = list(subjgroup)
    if len(subjgroup) != len(subjects):
        raise ValueError('subjgroup must have one label per subject (%d), '
                         'got %d' % (len(subjects), len(subjgroup)))
    subjdict = _group_members(subjgroup, subjects, skip_missing=True)

    # list groups: subject group label -> (list group label -> lists)
    def check_lists(labels):
        if len(labels) != len(lists):
            raise ValueError('listgroup must have one label per list (%d), '
                             'got %d' % (len(lists), len(labels)))
        return list(labels)

    if _is_unset(listgroup):
        listgroup = lists
    if is_nested_group(listgroup):
        # one list of labels per subject
        if len(listgroup) != len(subjects):
            raise ValueError('A nested listgroup must have one list of labels '
                             'per subject (%d), got %d' % (len(subjects), len(listgroup)))
        per_subject = {subj : check_lists(labels) for subj, labels in zip(subjects, listgroup)}
        listdict = {}
        for group, members in subjdict.items():
            labels = per_subject[members[0]]
            if any(per_subject[subj] != labels for subj in members[1:]):
                raise ValueError('Subjects grouped together by subjgroup (%r) '
                                 'must have the same listgroup labels' % (group,))
            listdict[group] = _group_members(labels, lists, skip_missing=True)
    else:
        # one label per list, shared by all subjects
        shared = _group_members(check_lists(listgroup), lists, skip_missing=True)
        listdict = {group : shared for group in subjdict}

    chunks = [(subj, lst) for subj in subjdict for lst in listdict[subj]]
    if not chunks:
        raise ValueError('Every subject or list is labeled None by subjgroup or '
                         'listgroup: there is nothing to analyze')

    is_clustering = analysis is fingerprint_helper
    if is_clustering and isinstance(features, (str, bytes)):
        features = [features]

    # with several chunks, parallel=True spreads the chunks over processes
    # and each chunk is analyzed serially; with a single chunk, the clustering
    # analyses spread its lists over processes instead
    parallel_chunks = bool(parallel) and len(chunks) > 1

    jobs = []
    rows = {label: i for i, label in enumerate(data.pres.index)}
    for subj, lst in chunks:
        s = chunk_egg(data, subjdict[subj], listdict[subj][lst], rows=rows)
        opts = dict(features=features, **kwargs)
        if is_clustering:
            opts.update({'parallel' : bool(parallel) and not parallel_chunks,
                         'n_jobs' : n_jobs})
            if kwargs.get('permute'):
                # seeds are drawn here, from numpy's global random state, so
                # that permutation results do not depend on `parallel`
                opts.update({'random_state' : int(np.random.randint(0, 2**31 - 1))})
        jobs.append((analysis, s, opts))

    if parallel_chunks:
        results = Parallel(n_jobs=n_jobs)(delayed(_run_chunk)(*job) for job in jobs)
    else:
        results = [_run_chunk(*job) for job in jobs]

    res = []
    for (subj, lst), result in zip(chunks, results):
        index = pd.MultiIndex.from_arrays([[subj],[lst]], names=[subjname, listname])
        opts = dict()
        if analysis_type == 'custom':
            result = np.atleast_1d(result)
            if len(result) != len(np.atleast_1d(results[0])):
                raise ValueError(
                    'The custom analysis function returned sequences of '
                    'different lengths for different lists (%d and %d): it '
                    'must return the same number of values for every list'
                    % (len(np.atleast_1d(results[0])), len(result)))
        if columns is not None:
            opts.update({'columns' : columns})
        elif analysis_type == 'fingerprint':
            opts.update({'columns' : features})
        elif analysis_type == 'irt':
            # one column per output transition, counted from 1
            opts.update({'columns' : range(1, len(result) + 1)})
        elif analysis_type in ['lagcrp', 'lagcrl']:
            # one column per lag, centered on lag 0
            max_lag = (len(result) - 1) // 2
            opts.update({'columns' : range(-max_lag, max_lag + 1)})
        res.append(pd.DataFrame([result], index=index, **opts))

    return pd.concat(res)
