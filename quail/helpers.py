#!/usr/bin/env python

import warnings
import pandas as pd
import numpy as np

def list2pd(all_data, subjindex=None, listindex=None):
    """
    Makes multi-indexed dataframe of subject data

    Parameters
    ----------
    all_data : list of lists of strings
        strings are either all presented or all recalled items, in the order of presentation or recall
        *should also work for presented / recalled ints and floats, if desired


    Returns
    ----------
    subs_list_of_dfs : multi-indexed dataframe
        dataframe of subject data (presented or recalled words/items), indexed by subject and list number
        cell populated by the term presented or recalled in the position indicated by the column number

    """
    # set default index if it is not defined
    # max_nlists = max(map(lambda x: len(x), all_data))
    listindex = [[idx for idx in range(len(sub))] for sub in all_data] if not listindex else listindex
    subjindex = [idx for idx,subj in enumerate(all_data)] if not subjindex else subjindex


    def make_multi_index(listindex, sub_num):
        return pd.MultiIndex.from_tuples([(sub_num,lst) for lst in listindex], names = ['Subject', 'List'])

    if len(all_data)==0 or (len(all_data)>0 and len(all_data[0])==0):
        # Even if empty data, we might want an index if passed?
        # But DataFrame without columns/data doesn't utilize index well.
        # If rec is empty but pres has shape, Egg expects rec to match pres index shape.
        return pd.DataFrame()

    listindex = list(listindex)
    subjindex = list(subjindex)

    def pad(sub_data):
        # pad ragged lists explicitly (pandas deprecated doing this implicitly)
        width = max(len(lst) for lst in sub_data)
        return [list(lst) + [None] * (width - len(lst)) for lst in sub_data]

    subs_list_of_dfs = [pd.DataFrame(pad(sub_data), index=make_multi_index(listindex[sub_num], subjindex[sub_num])) for sub_num,sub_data in enumerate(all_data) if sub_data]
    
    if not subs_list_of_dfs:
         return pd.DataFrame()

    return pd.concat(subs_list_of_dfs)

def format2tidy(df, subjname, listname, subjgroup, analysis=None, position=0):
    """
    Long ("tidy") table of analysis results for plotting.

    The table has one row per value of `df` and the columns 'Subject' (the
    first index level of `df`), `listname` (the second index level), the
    value (named after the analysis), `subjname` (the subject's label in
    `subjgroup`) and, depending on the analysis, 'Position' or 'Feature'.
    If `subjname` or `listname` is 'Subject', that column takes the place of
    the 'Subject' column.
    """
    value_names = {
        'spc' : 'Proportion Recalled',
        'pfr' : 'Probability of Recall: Position ' + str(position),
        'pnr' : 'Probability of Recall: Position ' + str(position),
        'lagcrp' : 'Conditional Response Probability',
        'fingerprint' : 'Clustering Score',
        'fingerprint_temporal' : 'Clustering Score',
        'accuracy' : 'Accuracy',
        'temporal' : 'Temporal clustering score',
    }
    melted_df = pd.melt(df.T)
    # the columns are taken by position: after melting, the first two are
    # named after the index levels of df, whatever those are called
    subjects = melted_df.iloc[:, 0]
    lists = melted_df.iloc[:, 1]
    values = melted_df.iloc[:, 2]
    # map each subject to its group label; mapping (instead of filling a
    # string column in place) keeps whatever type the labels have
    group_of = dict(zip(subjects.unique(), subjgroup))
    groups = subjects.map(group_of)

    if analysis not in value_names:
        melted_df[subjname] = groups.values
        return melted_df

    extra = None
    if analysis in ['spc', 'pfr', 'pnr']:
        extra, base = 'Position', list(df.columns)
    elif analysis == 'lagcrp':
        extra = 'Position'
        base = list(range(int(-len(df.columns.values)/2),int(len(df.columns.values)/2)+1))
    elif analysis in ['fingerprint', 'fingerprint_temporal']:
        extra, base = 'Feature', list(df.columns.values)

    value_name = value_names[analysis]
    reserved = [value_name] + ([extra] if extra else [])
    if subjname == listname:
        raise ValueError('subjname and listname must be different, both are '
                         '%r' % (subjname,))
    for name in (subjname, listname):
        if name in reserved:
            raise ValueError('%r cannot be used as subjname or listname: the '
                             'table of results already has a column with '
                             'that name' % (name,))

    # in the usual order: Subject, list, value, group, position/feature
    columns = {}
    if subjname == 'Subject':
        columns[subjname] = groups.values
    elif listname != 'Subject':
        columns['Subject'] = subjects.values
    columns[listname] = lists.values
    columns[value_name] = values.values
    columns[subjname] = groups.values
    if extra:
        columns[extra] = base * int(len(values) / len(base))
    return pd.DataFrame(columns, index=melted_df.index)

def recmat2egg(recmat, list_length=None):
        """
        Creates egg data object from zero-indexed recall matrix

        Parameters
        ----------
        recmat : list of lists (subs) of lists (encoding lists) of ints or 2D numpy array
            recall matrix representing serial positions of freely recalled words \
            e.g. [[[16, 15, 0, 2, 3, None, None...], [16, 4, 5, 6, 1, None, None...]]]

        list_length : int
            The length of each list (e.g. 16)


        Returns
        ----------
        egg : Egg data object
            egg data object computed from the recall matrix
        """
        from .egg import Egg as Egg

        pres = [[[str(word) for word in list(range(0,list_length))] for reclist in recsub] for recsub in recmat]
        rec = [[[str(word) for word in reclist if word is not None] for reclist in recsub] for recsub in recmat]

        return Egg(pres=pres,rec=rec)

def default_dist_funcs(dist_funcs, feature_example):
        """
        Fills in default distance metrics for fingerprint analyses
        """

        # copy so that the caller's dictionary is never modified
        dist_funcs = dict() if dist_funcs is None else dict(dist_funcs)

        def is_number(x):
            # python and numpy scalars (np.float32, np.int64, np.bool_, ...)
            return isinstance(x, (int, float, np.number, np.bool_))

        for key in feature_example:
            if key in dist_funcs:
                continue  # Preserve custom dist_funcs
            value = feature_example[key]
            if key == 'item':
                pass
            elif isinstance(value, (str, bytes)):
                dist_funcs[key] = 'match'
            elif is_number(value):
                dist_funcs[key] = 'euclidean'
            elif np.ndim(value) > 0 and all(is_number(i) for i in np.ravel(value)):
                dist_funcs[key] = 'euclidean'

        return dist_funcs

def stack_eggs(eggs, meta='concatenate'):
    '''
    Takes a list of eggs, stacks them and reindexes the subject number

    Parameters
    ----------
    eggs : list of Egg data objects
        A list of Eggs that you want to combine
    meta : string
        Determines how the meta data of each Egg combines. Default is 'concatenate'
        'concatenate' concatenates keys in meta data dictionary shared between eggs, and copies non-overlapping keys
        'separate' keeps the Eggs' meta data dictionaries separate, with each as a list index in the stacked meta data


    Returns
    ----------
    new_egg : Egg data object
        A mega egg comprised of the input eggs stacked together

    '''
    from .egg import Egg

    pres = [egg.pres.loc[sub,:].values.tolist() for egg in eggs for sub in egg.pres.index.levels[0].values.tolist()]
    rec = [egg.rec.loc[sub,:].values.tolist() for egg in eggs for sub in egg.rec.index.levels[0].values.tolist()]

    if meta == 'concatenate':
        new_meta = {}
        for egg in eggs:
            for key in egg.meta:
                if key in new_meta:
                    new_meta[key] = list(new_meta[key])
                    new_meta[key].extend(egg.meta.get(key))
                else:
                    new_meta[key] = egg.meta.get(key)

    elif meta == 'separate':
        new_meta = list(egg.meta for egg in eggs)

    return Egg(pres=pres, rec=rec, meta=new_meta)

def is_nested_group(group):
    """
    True if a grouping variable (listgroup) is given per subject, i.e. as a
    list of lists (one inner list of labels per subject), and False if it is
    flat (one label per list, shared by all subjects).  Strings are labels,
    never containers.
    """
    if isinstance(group, (str, bytes)) or len(group) == 0:
        return False
    return all(isinstance(el, (list, tuple, np.ndarray)) for el in group)

def crack_egg(egg, subjects=None, lists=None):
    '''
    Takes an egg and returns a subset of the subjects or lists

    Parameters
    ----------
    egg : Egg data object
        Egg that you want to crack

    subjects : list
        List of subject idxs

    lists : list
        List of lists idxs

    Returns
    ----------
    new_egg : Egg data object
        A sliced egg, good on a salad

    '''
    from .egg import Egg

    if hasattr(egg, 'features'):
        all_have_features = egg.features is not None
    else:
        all_have_features=False
    opts = {}

    if subjects is None:
        subjects = egg.pres.index.levels[0].values.tolist()
    elif type(subjects) is not list:
        subjects = [subjects]

    if lists is None:
        lists = egg.pres.index.levels[1].values.tolist()
    elif type(lists) is not list:
        lists = [lists]

    idx = pd.IndexSlice
    pres = egg.pres.loc[idx[subjects,lists],egg.pres.columns]
    rec = egg.rec.loc[idx[subjects,lists],egg.rec.columns]

    pres = [pres.loc[sub,:].values.tolist() for sub in subjects]
    rec = [rec.loc[sub,:].values.tolist() for sub in subjects]

    if all_have_features:
        features = egg.features.loc[idx[subjects,lists],egg.features.columns]
        opts['features'] = [features.loc[sub,:].values.tolist() for sub in subjects]

    # Preserve listgroup if it exists
    if hasattr(egg, 'listgroup') and egg.listgroup is not None:
        # Get list indices for slicing listgroup
        all_lists = egg.pres.index.levels[1].values.tolist()
        list_indices = [all_lists.index(l) for l in lists]
        all_subjects = egg.pres.index.levels[0].values.tolist()
        if is_nested_group(egg.listgroup):
            # one list of labels per subject: slice subjects, then lists
            sliced_listgroup = []
            for sub in subjects:
                sub_idx = all_subjects.index(sub)
                if sub_idx < len(egg.listgroup):
                    sub_listgroup = egg.listgroup[sub_idx]
                    sliced_listgroup.append([sub_listgroup[i] for i in list_indices if i < len(sub_listgroup)])
        else:
            # flat form: one label per list, shared by all subjects
            sliced_listgroup = [egg.listgroup[i] for i in list_indices if i < len(egg.listgroup)]
        if sliced_listgroup:
            opts['listgroup'] = sliced_listgroup

    # Preserve other optional fields
    if hasattr(egg, 'listname') and egg.listname is not None:
        opts['listname'] = egg.listname
    if hasattr(egg, 'subjgroup') and egg.subjgroup is not None:
        # Slice subjgroup for selected subjects
        all_subjects = egg.pres.index.levels[0].values.tolist()
        opts['subjgroup'] = [egg.subjgroup[all_subjects.index(s)] for s in subjects if all_subjects.index(s) < len(egg.subjgroup)]
    if hasattr(egg, 'subjname') and egg.subjname is not None:
        opts['subjname'] = egg.subjname
    if hasattr(egg, 'dist_funcs') and egg.dist_funcs is not None:
        opts['dist_funcs'] = egg.dist_funcs
    if hasattr(egg, 'meta') and egg.meta is not None:
        opts['meta'] = egg.meta

    return Egg(pres=pres, rec=rec, **opts)

def df2list(df):
    """
    Convert a MultiIndex df to list

    Parameters
    ----------

    df : pandas.DataFrame
        A MultiIndex DataFrame where the first level is subjects and the second
        level is lists (e.g. egg.pres)

    Returns
    ----------

    lst : a list of lists of lists of values
        The input df reformatted as a list

    """
    subjects = df.index.levels[0].values.tolist()
    lists = df.index.levels[1].values.tolist()
    idx = pd.IndexSlice
    df = df.loc[idx[subjects,lists],df.columns]
    lst = [df.loc[sub,:].values.tolist() for sub in subjects]
    return lst

def fill_missing(x):
    """
    Fills in missing lists (assumes end lists are missing)
    """

    # find subject with max number of lists
    maxlen = max([len(xi) for xi in x])

    subs = []

    for sub in x:
        if len(sub)<maxlen:
            for i in range(maxlen-len(sub)):
                sub.append([])
            new_sub = sub
        else:
            new_sub = sub
        subs.append(new_sub)
    return subs

def parse_egg(egg):
    """Parses an egg and returns fields"""
    pres_list = egg.get_pres_items().values[0]
    rec_list = egg.get_rec_items().values[0]
    feature_list = egg.get_pres_features().values[0]
    dist_funcs = egg.dist_funcs
    return pres_list, rec_list, feature_list, dist_funcs

def merge_pres_feats(pres, features):
    """
    Helper function to merge pres and features to support legacy features argument
    """

    sub = []
    for psub, fsub in zip(pres, features):
        exp = []
        for pexp, fexp in zip(psub, fsub):
            lst = []
            for p, f in zip(pexp, fexp):
                p.update(f)
                lst.append(p)
            exp.append(lst)
        sub.append(exp)
    return sub

def nanmean(x, axis=None):
    """
    np.nanmean without the "Mean of empty slice" RuntimeWarning: the mean of
    values that are all NaN (e.g. positions past the end of a short list) is
    NaN.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(x, axis=axis)

def r2z(r):
    """
    Function that calculates the Fisher z-transformation

    Parameters
    ----------
    r : int or ndarray
        Correlation value

    Returns
    ----------
    result : int or ndarray
        Fishers z transformed correlation value


    """
    with np.errstate(invalid='ignore', divide='ignore'):
        return 0.5 * (np.log(1 + r) - np.log(1 - r))

def z2r(z):
    """
    Function that calculates the inverse Fisher z-transformation

    Parameters
    ----------
    z : int or ndarray
        Fishers z transformed correlation value

    Returns
    ----------
    result : int or ndarray
        Correlation value


    """
    with np.errstate(invalid='ignore', divide='ignore'):
        return (np.exp(2 * z) - 1) / (np.exp(2 * z) + 1)

def shuffle_egg(egg):
    """ Shuffle an Egg's recalls"""
    from .egg import Egg
    pres, rec, features, dist_funcs = parse_egg(egg)

    if pres.ndim==1:
        pres = pres.reshape(1, pres.shape[0])
        rec = rec.reshape(1, rec.shape[0])
        features = features.reshape(1, features.shape[0])

    for ilist in range(rec.shape[0]):
        idx = np.random.permutation(rec.shape[1])
        rec[ilist,:] = rec[ilist,idx]

    return Egg(pres=pres, rec=rec, features=features, dist_funcs=dist_funcs)
