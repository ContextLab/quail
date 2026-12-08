#!/usr/bin/env python
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from ..helpers import is_nested_group
from .accuracy import accuracy_helper
from .spc import spc_helper
from .pnr import pnr_helper
from .lagcrp import lagcrp_helper
from .clustering import fingerprint_helper
from .irt import irt_helper, lagcrl_helper

analyses = {
    'accuracy' : accuracy_helper,
    'spc' : spc_helper,
    'pfr' : pnr_helper,
    'pnr' : pnr_helper,
    'lagcrp' : lagcrp_helper,
    'fingerprint' : fingerprint_helper,
    'temporal' : fingerprint_helper,
    'irt' : irt_helper,
    'lagcrl' : lagcrl_helper
}

# main analysis function
def analyze(egg, subjgroup=None, listgroup=None, subjname=None,
            listname=None, analysis=None, position=0, permute=False,
            n_perms=1000, parallel=False, match='exact',
            distance='euclidean', features=None, ts=None, n_jobs=-1,
            irt_from='onset'):
    """
    General analysis function that groups data by subject/list number and performs analysis.

    Parameters
    ----------
    egg : Egg data object
        The data to be analyzed

    subjgroup : list of strings or ints
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects.  Subjects with the same label
        are analyzed together.  If None (default), the egg's subjgroup is
        used; if that is not set either, every subject is its own group.

    subjname : string
        Name of the subject grouping variable.  If None (default), the egg's
        subjname is used ('Subject' unless it was changed).

    listgroup : list of strings or ints, or list of such lists
        String/int variables indicating how to group over list.  Either one
        label per list, shared by all subjects (e.g. [1, 1, 2, 2]), or one
        such list of labels per subject (e.g. [[1, 1, 2, 2], [2, 2, 1, 1]]).
        Lists with the same label are averaged.  If None (default), the
        egg's listgroup is used; if that is not set either, every list is
        its own group.  When subjects are grouped with subjgroup, the
        subjects of one group must share the same list labels.

    listname : string
        Name of the list grouping variable.  If None (default), the egg's
        listname is used ('List' unless it was changed).

    analysis : string
        This is the analysis you want to run.  Can be accuracy, spc, pfr,
        pnr, lagcrp, temporal, fingerprint, irt or lagcrl.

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
        that is most similar to the presented items will be selected. If smooth,
        a weighted average of all presented items will be used, where the
        weights are derived from the similarity between the recalled item and
        each presented item.

    distance : str
        The distance function used to compare presented and recalled items.
        Applies only to 'best' and 'smooth' matching approaches.  Can be any
        distance function supported by numpy.spatial.distance.cdist.

    features : str or list of str
        Feature(s) to use: the features to compute clustering for
        (fingerprint analysis), or the features used to compare presented
        and recalled items ('best' and 'smooth' matching in the other
        analyses).  Default is all features of the egg.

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

    Returns
    ----------
    result : quail.FriedEgg
        Class instance containing the analysis results

    """
    if analysis is None:
        raise ValueError('You must pass an analysis type.')

    if analysis not in analyses.keys():
        raise ValueError('Analysis not recognized. Choose one of the following: '
                        'accuracy, spc, pfr, pnr, lagcrp, fingerprint, '
                        'temporal, irt, lagcrl')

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

    if features is None:
        features = egg.feature_names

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

    if analysis == 'pfr':
        opts.update({'position' : 0})
    elif analysis == 'pnr':
        opts.update({'position' : position})
    if analysis == 'temporal':
        opts.update({'features' : ['Temporal']})
    if analysis in ['temporal', 'fingerprint']:
        opts.update({'permute' : permute, 'n_perms' : n_perms})
    if analysis in ['lagcrp', 'lagcrl']:
        opts.update({'ts' : ts})
    if analysis in ['irt', 'lagcrl']:
        opts.update({'irt_from' : irt_from})
    if analysis == 'irt':
        # the same columns for every chunk of the egg
        opts.update({'n_transitions' : max(egg.rec.shape[1] - 1, 0)})

    return FriedEgg(data=_analyze_chunk(egg, **opts), analysis=analysis,
                    list_length=egg.list_length, n_lists=egg.n_lists,
                    n_subjects=egg.n_subjects, position=position)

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

def _group_members(labels, values):
    """Maps each label (in order of first appearance) to the values carrying it"""
    members = {}
    for label, value in zip(labels, values):
        members.setdefault(label, []).append(value)
    return members

def _run_chunk(analysis, egg, kwargs):
    """Runs one analysis on one chunk of data (module level, so joblib can pickle it)"""
    return analysis(egg, **kwargs)

def _analyze_chunk(data, subjgroup=None, subjname='Subject', listgroup=None,
                   listname='List', analysis=None, analysis_type=None,
                   pass_features=False, features=None, parallel=False,
                   n_jobs=-1, **kwargs):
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
    subjdict = _group_members(subjgroup, subjects)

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
            listdict[group] = _group_members(labels, lists)
    else:
        # one label per list, shared by all subjects
        shared = _group_members(check_lists(listgroup), lists)
        listdict = {group : shared for group in subjdict}

    chunks = [(subj, lst) for subj in subjdict for lst in listdict[subj]]

    is_clustering = analysis is fingerprint_helper
    if is_clustering and isinstance(features, (str, bytes)):
        features = [features]

    # with several chunks, parallel=True spreads the chunks over processes
    # and each chunk is analyzed serially; with a single chunk, the clustering
    # analyses spread its lists over processes instead
    parallel_chunks = bool(parallel) and len(chunks) > 1

    jobs = []
    for subj, lst in chunks:
        s = data.crack(lists=listdict[subj][lst], subjects=subjdict[subj])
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
        if analysis_type == 'fingerprint':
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
