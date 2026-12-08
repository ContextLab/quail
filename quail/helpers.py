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

# names of the optional timing fields of an Egg (all in seconds)
TIME_FIELDS = ('rec_onsets', 'rec_offsets', 'pres_onsets', 'pres_offsets')

def n_items(row):
    """
    Number of items in one row of egg.pres or egg.rec: the position of the
    last cell that holds an item, plus one.  Padding cells ({'item': NaN} or
    None) after the last item are not counted.
    """
    n = 0
    for i, cell in enumerate(row):
        if has_item(cell):
            n = i + 1
    return n

def has_item(cell):
    """True if a cell of egg.pres or egg.rec holds an item (is not padding)"""
    if not isinstance(cell, dict) or 'item' not in cell:
        return False
    item = cell['item']
    if item is None:
        return False
    return not (isinstance(item, (float, np.floating)) and np.isnan(item))

def times2df(times, like, name):
    """
    Checks item times and puts them in a DataFrame shaped like `like`

    Parameters
    ----------
    times : list, np.ndarray or pd.DataFrame
        Times in seconds, as a nested list (subjects x lists x items; a
        single subject can be given as lists x items) or as a DataFrame with
        the same index as `like`.  None and NaN mark an unknown time.

    like : pd.DataFrame
        The items the times belong to (egg.rec or egg.pres)

    name : str
        Name of the field, for error messages (e.g. 'rec_onsets')

    Returns
    ----------
    df : pd.DataFrame
        Floats, with the index and columns of `like`; NaN where there is no
        item or the time is unknown.

    Raises
    ----------
    ValueError
        If the times do not line up with the items: a different number of
        subjects or lists, a list with fewer entries than it has items, a
        time where there is no item, or a value that is not a number.
    """
    kind = 'recalled' if name.startswith('rec') else 'presented'
    index = like.index
    subjects = list(dict.fromkeys(index.get_level_values(0)))

    if isinstance(times, pd.DataFrame):
        if len(times.index) != len(index) or not (times.index == index).all():
            raise ValueError(name + ' must have the same (subject, list) '
                             'index as the ' + kind + ' items')
        rows = [list(row) for row in times.values]
    else:
        def is_sequence(x):
            return isinstance(x, (list, tuple, np.ndarray))
        times = list(times) if is_sequence(times) else [times]
        # lists x items for a single subject -> subjects x lists x items
        if not all(is_sequence(lst) for sub in times
                   for lst in (sub if is_sequence(sub) else [sub])):
            times = [times]
        if len(times) != len(subjects):
            raise ValueError('%s has times for %d subject(s), but there are '
                             '%d subject(s) of %s items'
                             % (name, len(times), len(subjects), kind))
        rows = []
        for subject, sub in zip(subjects, times):
            n_lists = int((index.get_level_values(0) == subject).sum())
            if len(sub) > n_lists:
                raise ValueError('%s has times for %d lists of subject %r, '
                                 'who has %d list(s) of %s items'
                                 % (name, len(sub), subject, n_lists, kind))
            # as for the items, missing lists are assumed to be the last ones
            if not all(is_sequence(lst) for lst in sub):
                raise ValueError(name + ' must be a nested list: subjects x '
                                 'lists x items')
            rows.extend([list(lst) for lst in sub] + [[]] * (n_lists - len(sub)))

    values = np.full(like.shape, np.nan)
    for i, (label, row) in enumerate(zip(index, rows)):
        try:
            row = [np.nan if t is None else float(t) for t in row]
        except (TypeError, ValueError):
            raise ValueError('%s must hold numbers (seconds); list %r does '
                             'not' % (name, label)) from None
        n = n_items(like.iloc[i].values)
        if len(row) < n:
            raise ValueError('%s has %d time(s) for list %r, which has %d %s '
                             'item(s): give one time per item (NaN if a time '
                             'is unknown)' % (name, len(row), label, n, kind))
        if not np.all(np.isnan(row[n:])):
            raise ValueError('%s has more times for list %r than the list '
                             'has %s items (%d)' % (name, label, kind, n))
        values[i, :n] = row[:n]
    return pd.DataFrame(values, index=index, columns=like.columns)

def format2tidy(df, subjname, listname, subjgroup, analysis=None, position=0):
    """
    Long ("tidy") table of analysis results for plotting.

    The table has one row per value of `df` and the columns 'Subject' (the
    first index level of `df`), `listname` (the second index level), the
    value (named after the analysis), `subjname` (the subject's label in
    `subjgroup`) and, depending on the analysis, 'Position', 'Feature' or
    'Output transition'.  For the 'irt' and 'lagcrl' analyses the value
    column is 'Inter-response time (s)'; the extra column is 'Output
    transition' for 'irt' (1 for the time between the first and second
    response, and so on) and 'Position' (the lag) for 'lagcrl', as for
    'lagcrp'.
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
        'irt' : 'Inter-response time (s)',
        'lagcrl' : 'Inter-response time (s)',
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
    elif analysis == 'irt':
        extra, base = 'Output transition', list(df.columns)
    elif analysis in ['lagcrp', 'lagcrl']:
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

    Notes
    ----------
    Recall and presentation times (rec_onsets, rec_offsets, pres_onsets,
    pres_offsets; in seconds) are stacked along with the items.  If only some
    of the eggs have a given kind of time, the stacked egg has it, with NaN
    for every item of the eggs without it, and a warning is given.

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

    times = {}
    for name in TIME_FIELDS:
        has = [getattr(egg, name, None) is not None for egg in eggs]
        if not any(has):
            continue
        if not all(has):
            warnings.warn('Only some of the stacked eggs have ' + name + ': '
                          'the times of the other eggs are set to NaN.')
        stacked = []
        for egg in eggs:
            df = getattr(egg, name, None)
            if df is None:
                like = egg.rec if name.startswith('rec') else egg.pres
                df = pd.DataFrame(np.nan, index=like.index, columns=like.columns)
            stacked.extend(df.loc[sub,:].values.tolist()
                           for sub in df.index.levels[0].values.tolist())
        times[name] = stacked

    return Egg(pres=pres, rec=rec, meta=new_meta, **times)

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
        A sliced egg, good on a salad.  Recall and presentation times, if
        the egg has them, are sliced in the same way.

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

    # recall and presentation times (eggs pickled whole by older versions
    # of quail do not have these attributes)
    for name in TIME_FIELDS:
        times = getattr(egg, name, None)
        if times is not None:
            times = times.loc[idx[subjects,lists],times.columns]
            opts[name] = [times.loc[sub,:].values.tolist() for sub in subjects]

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
