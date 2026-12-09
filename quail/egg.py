#!/usr/bin/env python
import time
import joblib
import warnings
import pandas as pd
import numpy as np
from .analysis.analysis import analyze
from .plot import plot
from .helpers import (list2pd, default_dist_funcs, crack_egg, fill_missing,
                      merge_pres_feats, df2list, times2df, TIME_FIELDS,
                      expand_listgroup, add_rec_temporal,
                      convert_old_temporal, old_temporal_alias)

# -- the fried egg file format -------------------------------------------------
#
# Version 2 (quail 0.3.0).  A fried egg file is a dictionary saved with
# joblib that holds only plain Python objects and numpy arrays, so that a file
# written with one version of pandas can be read with any other: a pickled
# DataFrame cannot (pandas 2 cannot unpickle the string columns and labels of
# pandas 3, for example).  The table of results is saved as the dictionary
# that _frame_to_plain returns and is rebuilt by _frame_from_plain.
#
# Version 1 (development versions of quail 0.3.0, never released) saved the
# DataFrame itself under 'data' and had no 'format_version'.  Such files still
# load wherever pandas can unpickle them (see quail.load.load_fegg).
FEGG_FORMAT_VERSION = 2

# numpy kinds of the columns and index levels that are saved as numpy arrays:
# booleans, integers, floats, complex numbers, times and time differences
_PLAIN_KINDS = 'biufcmM'


def _plain_dtype(dtype):
    """The name of a numpy dtype that is saved as it is, None for the others"""
    if isinstance(dtype, np.dtype) and dtype.kind in _PLAIN_KINDS:
        return str(dtype)
    return None


def _plain_list(values):
    """A list of Python objects, with the missing value of pandas as None"""
    return [None if v is pd.NA else v for v in values.tolist()]


def _index_to_plain(index):
    if isinstance(index, pd.RangeIndex):
        return {'kind': 'range', 'range': (index.start, index.stop, index.step),
                'names': [index.name]}
    levels = []
    for i in range(index.nlevels):
        level = index.get_level_values(i)
        levels.append({'labels': _plain_list(level),
                       'dtype': _plain_dtype(level.dtype)})
    return {'kind': 'multi' if isinstance(index, pd.MultiIndex) else 'flat',
            'levels': levels, 'names': list(index.names)}


def _index_from_plain(saved):
    names = list(saved['names'])
    if saved['kind'] == 'range':
        start, stop, step = saved['range']
        return pd.RangeIndex(start, stop, step, name=names[0])
    # labels without a saved dtype (strings, mixed labels) get the dtype the
    # running pandas gives them: object in pandas 2, str in pandas 3
    levels = [pd.Index(level['labels'], dtype=level['dtype'],
                       tupleize_cols=False)
              for level in saved['levels']]
    if saved['kind'] == 'multi':
        return pd.MultiIndex.from_arrays(levels, names=names)
    return levels[0].rename(names[0])


def _frame_to_plain(frame):
    """
    A DataFrame as a dictionary of plain Python objects and numpy arrays

    'values' has one entry per column: a numpy array for boolean, numeric and
    time columns, and a list of Python objects for every other column (text,
    objects, and the extension types of pandas, whose missing values become
    None).  'dtypes' has the numpy dtype name of each column saved as an
    array, 'str' for text columns and 'object' for the others.  'index' and
    'columns' hold the labels as lists (one per level), the level names, and
    the numpy dtype name of numeric levels.  Labels and values that are not
    numbers or text are saved as they are.
    """
    values, dtypes = [], []
    for i in range(frame.shape[1]):
        column = frame.iloc[:, i]
        dtype = _plain_dtype(column.dtype)
        if dtype is not None:
            values.append(column.to_numpy())
            dtypes.append(dtype)
        else:
            values.append(_plain_list(column))
            is_text = (column.dtype != object
                       and pd.api.types.is_string_dtype(column.dtype))
            dtypes.append('str' if is_text else 'object')
    return {'quail_table': FEGG_FORMAT_VERSION,
            'values': values,
            'dtypes': dtypes,
            'index': _index_to_plain(frame.index),
            'columns': _index_to_plain(frame.columns)}


def _is_plain_frame(saved):
    return (isinstance(saved, dict) and 'quail_table' in saved
            and all(key in saved for key in ('values', 'dtypes', 'index', 'columns')))


def _frame_from_plain(saved):
    """The DataFrame that _frame_to_plain saved"""
    index = _index_from_plain(saved['index'])
    columns = _index_from_plain(saved['columns'])
    values, dtypes = saved['values'], saved['dtypes']
    if values and all(isinstance(v, np.ndarray) for v in values) \
            and len(set(dtypes)) == 1:
        # one block, as the analyses return
        return pd.DataFrame(np.column_stack(values), index=index, columns=columns)
    series = {}
    for i, (column, dtype) in enumerate(zip(values, dtypes)):
        if isinstance(column, np.ndarray):
            series[i] = pd.Series(column, index=index)
        elif dtype == 'str':
            # text: the dtype the running pandas gives to text
            series[i] = pd.Series(column, index=index,
                                  dtype=None if len(column) else object)
        else:
            series[i] = pd.Series(column, index=index, dtype=object)
    frame = pd.DataFrame(series, index=index)
    frame.columns = columns
    return frame


def _written_by():
    """The versions that wrote a file (to explain a file that cannot be read)"""
    import platform
    from importlib.metadata import version, PackageNotFoundError
    try:
        quail_version = version('quail')
    except PackageNotFoundError:
        quail_version = None
    return {'quail': quail_version, 'pandas': pd.__version__,
            'numpy': np.__version__, 'python': platform.python_version()}


class Egg(object):
    """
    Data object for the quail package

    An Egg data object contains the data you need to analyze free recall experiments.
    This can be a single subject's data, or a group of subjects.  An Egg is comprised of
    a number of fields: the pres field contains the words/stimuli presented to the subject.
    The rec field contains the words/stimuli recalled by the subject. The feature field
    is optional, but may contain a dictionary of features for each stimulus.  This
    field is necessary to run the fingerprint analyses. Related to the features
    is the dist_funcs dictionary (also optional).  This dictionary specifies
    a set of distance functions required for the fingerprint analyses.  Finally,
    the meta field is an optional dictionary that contains any details useful for
    identifying the egg object

    Parameters
    ----------

    pres : list, np.ndarray, or pd.DataFrame
        Presented stimuli/stimulus features. Can be provided as:

        - Nested list: list (subjects) of lists (lists) of lists (items) of strings or dicts
        - NumPy array: Same structure as nested list
        - Pandas DataFrame: Multi-indexed DataFrame where each cell is a dict with 'item' key
          and optional feature keys. Index should be (subject, list) MultiIndex.

        For lists/arrays, each item can be a string representing the stimulus or a
        dictionary with 'item' key for the stimulus name and additional keys for features.
        Presented items without a 'temporal' feature are given one: their
        serial position in the list, counted from 0.  If the same item is
        presented more than once in a list, each presentation is a separate
        item with its own position.
        (Development versions of quail after 0.2.2 named this feature
        'Temporal': items that use that name are converted to 'temporal',
        and 'Temporal' is accepted, with a DeprecationWarning, where feature
        names are given.)

    rec : list, np.ndarray, or pd.DataFrame
        Recalled stimuli/stimulus features. Same format options as pres.
        A recalled item is the presented item of its list with the same
        'item' value.  If that item was presented more than once, its first
        recall counts as the first presentation, its second recall as the
        second, and so on (a further recall is a repeat).  Recalled items
        given as lists without a 'temporal' feature get the 'temporal'
        value (serial position) of the presented item they are; a recalled
        item that was not presented on its list (an intrusion) gets NaN.
        Clustering scores with match='exact' never read the features of
        recalled items, so this value only matters for match='best'.

    features : list (subjects) of lists (experiment) of lists (list/block) of strings or dictionaries.
        This is DEPRECATED, but left in for legacy support. This is a nested list
        containing the stimuli/stimulus features. The outer list groups the data
        into subjects, the middle list groups the data into experiments and the
        inner list groups the data into stimuli presented together in one block
        (or list). Each item within the list should be a dictionary representing
        stimulus features. Each dictionary should contain a text (str) label as
        the key and a value of the following types: string, int, float, list, array.

    dist_funcs : dict (optional)
        A dictionary of distance functions for stimulus features. Each key
        should be the name of a feature and each value one of: the name of
        one of quail's distance functions ('match', 'euclidean' or
        'correlation'); the name of a metric of
        scipy.spatial.distance.cdist (e.g. 'cosine'); or a function
        `f(a, b)` that returns the distance between two values of the
        feature as a number (e.g. `dist_funcs['feature_n'] = lambda a, b:
        abs(a - b)`).  Strings are only looked up as names, never evaluated
        as code.  Features without an entry get a default: 'match' for text
        and 'euclidean' for numbers and vectors (see `reset_dist_funcs`).
        An egg whose dist_funcs holds a function cannot be saved with
        `Egg.save`: use a name, or set the function again after loading.

    meta : dict (optional)
        Meta data about the study (i.e. version, description, date, etc.) can be saved here.

    subjgroup : list of strings or ints (optional)
        String/int variables indicating how to group over subjects.  Must be
        the length of the number of subjects

    subjname : string (optional)
        Name of the subject grouping variable. Default is 'Subject'.

    listgroup : list of strings or ints, list of such lists, or dict (optional)
        String/int variables indicating how to group over list.  Must be
        the length of the number of lists; or one such list of labels per
        subject; or, for counterbalanced designs, a dictionary
        {'cbs': [labels of order 0, labels of order 1, ...], 'subj_cb':
        [number of the order of each subject]}, which is stored as one list
        of labels per subject.

    listname : string (optional)
        Name of the list grouping variable. Default is 'List'.

    recmat : list (subjects) of lists (experiment) of lists (list/block) of ints.
        An egg can be optionally created directly from recall matrices. A recall
        matrix specifies sequences by listing out there indices in the order they
        were recalled (e.g. [4, 2, 1, None, None]).

    list_length : int
        The length of the presented lists.  Used to create an egg from a recall
        matrix (optional).  If list_length is not passed, the length of the
        presented lists is assumed to be the length of the first list passed.

    rec_onsets : list, np.ndarray, or pd.DataFrame (optional)
        The time at which each recall started, in seconds from the start of
        the recall period of its list.  Either a nested list shaped like rec
        (subjects x lists x recalled items) or a DataFrame with the same
        index as the rec DataFrame.  There must be one time for every
        recalled item, including repeated recalls and recalls of items that
        were not presented; use NaN (or None) for a time that is not known.
        Times are expected to be in order of recall, but this is not
        checked.  Needed for the 'irt' and 'lagcrl' analyses.  Default is
        None (no recall times).

    rec_offsets : list, np.ndarray, or pd.DataFrame (optional)
        The time at which each recall ended (e.g. the end of the spoken
        word), in seconds from the start of the recall period of its list.
        Same format as rec_onsets, which must be given as well.  An offset
        may not be earlier than the onset of the same recall.  Default is
        None.

    pres_onsets : list, np.ndarray, or pd.DataFrame (optional)
        The time at which each item was presented, in seconds from the start
        of its list.  Same format as rec_onsets, but shaped like pres.
        Default is None (no presentation times).

    pres_offsets : list, np.ndarray, or pd.DataFrame (optional)
        The time at which the presentation of each item ended, in seconds
        from the start of its list.  Same format as pres_onsets, which must
        be given as well.  Default is None.

    Attributes
    ----------

    pres : Pandas.DataFrame
        A multi-index Pandas DataFrame representing the stimuli presented. The
        rows of the dataframe created represent distinct presentation blocks and
        the columns represent stimuli presented within a block. Each cell of the
        dataframe is a dictionary where the 'item' key is a text label of
        the stimulus and any other text keys are features of the presented
        stimulus. The dataframe index will be a multi-index, where the first
        level represents the subject number and the second level represents the
        list (or presentation block) number.

    rec : Pandas.DataFrame
        A multi-index Pandas DataFrame representing the stimuli recalled. The
        rows of the dataframe created represent distinct presentation blocks and
        the columns represent recall positions within a block. Each cell of the
        dataframe is a dictionary where the 'item' key is a text label of
        the stimulus and any other text keys are features of the recalled
        stimulus. The dataframe index will be a multi-index, where the first
        level represents the subject number and the second level represents the
        list (or presentation block) number.

    rec_onsets, rec_offsets : Pandas.DataFrame or None
        Onset and offset time of each recall, in seconds from the start of
        the recall period of its list: DataFrames of floats with the same
        index and columns as rec, and NaN where there is no recall (or the
        time is not known).  None if the egg was made without them.

    pres_onsets, pres_offsets : Pandas.DataFrame or None
        Onset and offset time of each presented item, in seconds from the
        start of its list: DataFrames of floats with the same index and
        columns as pres.  None if the egg was made without them.

    n_subjects : int
        Number of subjects in the egg object

    n_lists : int
        Number of lists per subject

    list_length : int
        Number of stimuli in the lists

    date_created : time
        A timestamp when the egg was created

    """

    def __init__(self, pres=None, rec=None, features=None, dist_funcs=None,
                 meta=None, subjgroup=None, subjname='Subject', listgroup=None,
                 listname='List', date_created=None, recmat=None,
                 list_length=None, rec_onsets=None, rec_offsets=None,
                 pres_onsets=None, pres_offsets=None):

        # 'Temporal', the name of the serial position feature in development
        # versions of quail 0.3.0, is accepted for 'temporal'
        dist_funcs = old_temporal_alias(dist_funcs, 'dist_funcs')

        # handle if recmat is passed
        if recmat is not None:
            if list_length is None:
                warnings.warn('Recall matrix passed, but list_length was not '
                              'defined. Inferring from length of first list')
                list_length = len(recmat[0][0])
            pres = [[[str(word) for word in list(range(0,list_length))] for reclist in recsub] for recsub in recmat]
            rec = [[[str(word) for word in reclist if word is not None] for reclist in recsub] for recsub in recmat]
        # handle if DataFrames are passed directly
        elif isinstance(pres, pd.DataFrame) and isinstance(rec, pd.DataFrame):
            # DataFrames passed directly - use them as-is after validation
            # Ensure DataFrames have proper MultiIndex
            if not isinstance(pres.index, pd.MultiIndex):
                raise ValueError("DataFrame pres must have a MultiIndex (subject, list)")
            if not isinstance(rec.index, pd.MultiIndex):
                raise ValueError("DataFrame rec must have a MultiIndex (subject, list)")

            # items that carry the old name of the serial position feature
            # ('Temporal') are converted, in place
            convert_old_temporal([pres.values.tolist()], [rec.values.tolist()])

            # Get sample item to extract dist_funcs
            sample_item = pres.iloc[0, 0]
            if isinstance(sample_item, dict):
                self.dist_funcs = default_dist_funcs(dist_funcs, sample_item)
            else:
                self.dist_funcs = dist_funcs or {}

            # Assign directly
            self.pres = pres.map(lambda x: {'item': np.nan} if pd.isnull(x) else x)
            self.rec = rec.map(lambda x: {'item': np.nan} if pd.isnull(x) else x)
            self.feature_names = list(self.get_pres_features()[0][0][0]) if len(pres) > 0 else []
            self.subjgroup = subjgroup
            self.subjname = subjname
            self.listgroup = listgroup
            self.listname = listname
            self.n_subjects = len(self.pres.index.levels[0].values)
            self.n_lists = len(self.pres.index.levels[1].values)
            self.list_length = len(self.pres.columns)
            self.listgroup = expand_listgroup(listgroup, self.n_subjects,
                                              self.n_lists)

            if meta is None:
                self.meta = {}
            else:
                self.meta = meta

            if date_created is None:
                self.date_created = time.strftime("%c")
            else:
                self.date_created = date_created

            self._set_times(rec_onsets, rec_offsets, pres_onsets, pres_offsets)

            return  # Early return - DataFrame path complete
        else:
            # check to see if pres is a list(list(list))
            if not all(isinstance(item, list) for sub in pres for item in sub):
                pres = [pres]

            # check to see if rec is a list(list(list))
            if not all(isinstance(item, list) for sub in rec for item in sub):
                rec = [rec]

        # make sure each subject has same number of lists
        pres = fill_missing(pres)
        rec = fill_missing(rec)

        # if pres is strings, reformat
        if len(pres)>0 and len(pres[0])>0 and len(pres[0][0])>0 and type(pres[0][0][0]) is not dict:
             pres = [[[{'item' : x} for x in y] for y in z] for z in pres]

        # if rec is strings, reformat
        # Check for empty lists
        # (judged from the first recalled item of the egg: the first list
        # may have no recalls)
        first_rec = next((x for z in rec for y in z for x in y), None)
        if first_rec is not None and type(first_rec) is not dict:
            rec = [[[{'item' : x} for x in y] for y in z] for z in rec]

        # items that carry the old name of the serial position feature
        # ('Temporal') are converted, in place
        convert_old_temporal(pres, rec)

        # if item is missing from pres, add it
        if len(pres)>0 and len(pres[0])>0 and len(pres[0][0])>0 and 'item' not in pres[0][0][0]:
            [[[x.update({'item' : i}) for i, x in enumerate(y)] for y in z] for z in pres]
        if len(pres)>0 and len(pres[0])>0 and len(pres[0][0])>0 and 'temporal' not in pres[0][0][0]:
            [[[x.update({'temporal' : i}) for i, x in enumerate(y)] for y in z] for z in pres]

        # if item is missing from rec, add it
        first_rec = next((x for z in rec for y in z for x in y), None)
        if first_rec is not None and 'item' not in first_rec:
            [[[x.update({'item' : i}) for i, x in enumerate(y)] for y in z] for z in rec]
        # a recalled item without a 'temporal' feature gets the serial
        # position ('temporal' value) of the presented item it is; NaN if it
        # was not presented on its list (see helpers.add_rec_temporal)
        add_rec_temporal(pres, rec)

        # attach features and dist funcs if they are passed
        if features is not None:
            if not all(isinstance(item, list) for sub in features for item in sub):
                features = [features]
            features = fill_missing(features)
            pres = merge_pres_feats(pres, features)
            convert_old_temporal(pres, rec)

        # add default dist funcs if some or all are not provided
        self.dist_funcs = default_dist_funcs(dist_funcs, pres[0][0][0])

        # attach the rest of the variables
        self.pres = list2pd(pres).map(lambda x: {'item' : np.nan} if pd.isnull(x) else x)
        self.feature_names = list(self.get_pres_features()[0][0][0])
        self.rec = list2pd(rec).map(lambda x: {'item' : np.nan} if pd.isnull(x) else x)
        self.subjgroup=subjgroup
        self.subjname=subjname
        self.listgroup=listgroup
        self.listname=listname
        self.n_subjects = len(self.pres.index.levels[0].values)
        self.n_lists = len(self.pres.index.levels[1].values)
        self.list_length = len(self.pres.columns)
        self.listgroup = expand_listgroup(listgroup, self.n_subjects,
                                          self.n_lists)

        if meta is None:
            self.meta = {}
        else:
            self.meta = meta

        if date_created is None:
            self.date_created = time.strftime("%c")
        else:
            self.date_created = date_created

        self._set_times(rec_onsets, rec_offsets, pres_onsets, pres_offsets)

    def _set_times(self, rec_onsets, rec_offsets, pres_onsets, pres_offsets):
        """
        Checks the recall and presentation times and stores them as float
        DataFrames shaped like self.rec and self.pres (or None)
        """
        given = dict(rec_onsets=rec_onsets, rec_offsets=rec_offsets,
                     pres_onsets=pres_onsets, pres_offsets=pres_offsets)
        for kind, like in (('rec', self.rec), ('pres', self.pres)):
            onsets, offsets = given[kind + '_onsets'], given[kind + '_offsets']
            if onsets is None and offsets is not None:
                raise ValueError('%s_offsets were given without %s_onsets'
                                 % (kind, kind))
            if onsets is not None:
                onsets = times2df(onsets, like, kind + '_onsets')
            if offsets is not None:
                offsets = times2df(offsets, like, kind + '_offsets')
                early = (offsets < onsets).values
                if early.any():
                    row, col = np.argwhere(early)[0]
                    raise ValueError(
                        '%s_offsets must not be earlier than %s_onsets: item '
                        '%d of list %r has onset %g s and offset %g s'
                        % (kind, kind, col, like.index[row],
                           onsets.iloc[row, col], offsets.iloc[row, col]))
            setattr(self, kind + '_onsets', onsets)
            setattr(self, kind + '_offsets', offsets)

    def reset_dist_funcs(self):
        """
        Restores the default distance function of every feature

        The defaults are inferred from the first presented item, as when an
        egg is made without dist_funcs: 'match' for features that are text,
        'euclidean' for features that are numbers or vectors of numbers.
        Any distance function set by hand is replaced.

        Returns
        ----------
        dist_funcs : dict
            The egg's new dist_funcs (feature -> name of distance function)
        """
        first = self.pres.iloc[0, 0] if self.pres.size > 0 else None
        if isinstance(first, dict):
            self.dist_funcs = default_dist_funcs(None, first)
        else:
            self.dist_funcs = {}
        return self.dist_funcs

    def get_pres_items(self):
        """
        Returns a df of presented items
        """
        return self.pres.map(lambda x: x['item'])

    def get_pres_features(self, features=None):
        """
        Returns a df of features for presented items
        """
        features = old_temporal_alias(features)
        if features is None:
            features = self.dist_funcs.keys()
        elif not isinstance(features, list):
            features = [features]
        return self.pres.map(lambda x: {k:v for k,v in x.items() if k in features} if x is not None else None)

    def get_rec_items(self):
        """
        Returns a df of recalled items
        """
        return self.rec.map(lambda x: x['item'] if x is not None else x)

    def get_rec_features(self, features=None):
        """
        Returns a df of features for recalled items
        """
        features = old_temporal_alias(features)
        if features is None:
            features = self.dist_funcs.keys()
        elif not isinstance(features, list):
            features = [features]
        return self.rec.map(lambda x: {k:v for k,v in x.items() if k != 'item'} if x is not None else None)

    def get_rec_onsets(self):
        """
        Returns a df of the onset time of each recall

        Returns
        ----------
        onsets : pandas.DataFrame or None
            Seconds from the start of the recall period of each list, with
            the same index (subject, list) and columns (recall position) as
            egg.rec; NaN where there is no recall.  None if the egg has no
            recall times.
        """
        return getattr(self, 'rec_onsets', None)

    def get_rec_offsets(self):
        """
        Returns a df of the offset (end) time of each recall

        Returns
        ----------
        offsets : pandas.DataFrame or None
            Seconds from the start of the recall period of each list, with
            the same index (subject, list) and columns (recall position) as
            egg.rec; NaN where there is no recall.  None if the egg has no
            recall offset times.
        """
        return getattr(self, 'rec_offsets', None)

    def get_pres_onsets(self):
        """
        Returns a df of the onset time of each presented item

        Returns
        ----------
        onsets : pandas.DataFrame or None
            Seconds from the start of each list, with the same index
            (subject, list) and columns (presentation position) as egg.pres.
            None if the egg has no presentation times.
        """
        return getattr(self, 'pres_onsets', None)

    def get_pres_offsets(self):
        """
        Returns a df of the offset (end) time of each presented item

        Returns
        ----------
        offsets : pandas.DataFrame or None
            Seconds from the start of each list, with the same index
            (subject, list) and columns (presentation position) as egg.pres.
            None if the egg has no presentation offset times.
        """
        return getattr(self, 'pres_offsets', None)


    def info(self):
        """
        Print info about the data egg
        """
        print('Number of subjects: ' + str(self.n_subjects))
        print('Number of lists per subject: ' + str(self.n_lists))
        print('Number of stimuli per list: ' + str(self.list_length))
        print('Date created: ' + str(self.date_created))
        print('Meta data: ' + str(self.meta))

        def describe(kind):
            if getattr(self, kind + '_onsets', None) is None:
                return 'no'
            if getattr(self, kind + '_offsets', None) is None:
                return 'onsets'
            return 'onsets and offsets'
        print('Recall times: ' + describe('rec') + '; presentation times: ' +
              describe('pres'))

    def save(self, fname, compression='zlib'):
        """
        Save method for the Egg object

        The data will be saved as a 'egg' file, which is a dictionary containing
        the elements of a Egg saved using `joblib`.  Recall and presentation
        times (in seconds) are saved under the keys 'rec_onsets',
        'rec_offsets', 'pres_onsets' and 'pres_offsets' (None for those the
        egg does not have).

        Parameters
        ----------

        fname : str
            A name for the file.  If the file extension (.egg) is not specified,
            it will be appended.

        compression : str
            options: https://joblib.readthedocs.io/en/latest/generated/joblib.dump.html

        Raises
        ----------
        ValueError
            If a distance function in dist_funcs is a function rather than
            a name.  Functions are not written to egg files (a file that
            holds one could not be read back reliably, and reading it would
            run code).  Use the name of a distance function, or save the egg
            with named distance functions and set the function again after
            loading.

        """

        for feature, spec in (self.dist_funcs or {}).items():
            if not isinstance(spec, (str, bytes)):
                raise ValueError(
                    'Cannot save this egg: the distance function of feature '
                    '%r is a function (%r), and functions are not written to '
                    'egg files. Set egg.dist_funcs[%r] to the name of a '
                    'distance function (e.g. with egg.reset_dist_funcs()) '
                    'before saving, and set your function again after '
                    'loading.' % (feature, spec, feature))

        # put egg vars into a dict
        egg = {
            'pres' : df2list(self.pres),
            'rec' : df2list(self.rec),
            'dist_funcs' : self.dist_funcs,
            'subjgroup' : self.subjgroup,
            'subjname' : self.subjname,
            'listgroup' : self.listgroup,
            'listname' : self.listname,
            'date_created' : self.date_created,
            'meta' : self.meta
        }
        for name in TIME_FIELDS:
            times = getattr(self, name, None)
            egg[name] = None if times is None else df2list(times)

        # if extension wasn't included, add it
        if fname[-4:]!='.egg':
            fname+='.egg'

        # save
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            joblib.dump(egg, fname, compress=compression)

    def crack(self, subjects=None, lists=None):
        """
        Wraps crack_egg function to take an egg and returns a subset of the
        subjects and/or lists

        Parameters
        ----------
        subjects : list
            List of subject idxs (default: all subjects)

        lists : list
            List of lists idxs (default: all lists)

        Returns
        ----------
        new_egg : Egg data object
            A new egg holding only the requested subset of subjects and lists
            (with their recall and presentation times, if the egg has them)
        """
        return crack_egg(self, subjects, lists)

    def to_dict(self):
        """
        Returns the egg's tables as lists of records (one per list)

        Returns
        ----------
        egg_dict : dict
            'pres' and 'rec': one dictionary per list, mapping position to
            item.  If the egg has recall or presentation times, also
            'rec_onsets', 'rec_offsets', 'pres_onsets' and/or 'pres_offsets':
            one dictionary per list, mapping position to time in seconds.
        """
        egg_dict = {
            'pres' : self.pres.to_dict(orient='records'),
            'rec' : self.rec.to_dict(orient='records'),
        }
        for name in TIME_FIELDS:
            times = getattr(self, name, None)
            if times is not None:
                egg_dict[name] = times.to_dict(orient='records')
        return egg_dict

    def to_json(self):
        """
        Returns the egg's tables as JSON strings

        Returns
        ----------
        egg_dict : dict
            The same keys as Egg.to_dict; each value is a JSON string holding
            one record per list (times in seconds, null where there is no
            item).
        """
        egg_dict = {
            'pres' : self.pres.to_json(orient='records'),
            'rec' : self.rec.to_json(orient='records'),
        }
        for name in TIME_FIELDS:
            times = getattr(self, name, None)
            if times is not None:
                egg_dict[name] = times.to_json(orient='records')
        return egg_dict

    def analyze(self, analysis=None, **kwargs):
        """
        Calls analyze function (see quail.analyze for the analyses and their
        arguments)
        """
        return analyze(self, analysis=analysis, **kwargs)

class FriedEgg(object):
    """
    Object containing results of a quail analyses

    Parameters
    ----------
    data : Pandas.DataFrame
        Dataframes containing result of an analysis

    analysis : str
        The type of analysis (e.g. lag-crp)

    list_length : int
        Length of the lists

    n_lists : int
        Number of lists

    n_subjects : int
        Number of subjects

    position : int
        Position argument (for pnr/pfr)

    date_created : str
        Date the egg was created

    meta : dict
        Meta data

    Attributes
    ----------

    data : Pandas.DataFrame
        Dataframes containing result of an analysis

    analysis : str
        The type of analysis (e.g. lag-crp)

    """

    def __init__(self, data=None, analysis=None, list_length=None, n_lists=None,
                 n_subjects=None, position=None, date_created=None, meta=None):

        self.data=data
        self.analysis=analysis
        self.list_length=list_length
        self.n_lists=n_lists
        self.n_subjects=n_subjects
        self.position=position
        self.date_created=date_created
        self.meta = meta
        if self.date_created is None:
            self.date_created = time.strftime("%c")
        else:
            self.date_created = date_created

    def plot(self, **kwargs):
        """
        Plots the results (see quail.plot for the arguments)

        Parameters
        ----------
        **kwargs
            Passed on to quail.plot, e.g. plot_type, plot_style, title,
            legend, ylim, save_path and ax, and any keyword of the seaborn
            function that draws the plot.

        Returns
        ----------
        ax : matplotlib.axes.Axes or numpy.ndarray
            What quail.plot returns for these results: the axes of the plot
            (an array of axes for plot_type='grid').
        """
        return plot(self, **kwargs)

    def summary(self, by=None):
        """
        Mean, standard deviation, standard error and count of each column

        The statistics are computed across the rows of `data` (one row per
        subject group and list group), without changing `data`.

        Parameters
        ----------
        by : str, int or None
            None (default): every row of `data` is one observation.
            'Subject' or 'List' (or the name of that index level if it was
            renamed with subjname/listname, or its number, 0 or 1): the rows
            are first averaged within each value of that level, skipping
            NaN, so that each subject (or each list) is one observation.
            Use by='Subject' for statistics across subjects.

        Returns
        ----------
        summary : pandas.DataFrame
            One column per column of `data` and the rows 'mean', 'std' (the
            sample standard deviation, ddof=1), 'sem' (std divided by the
            square root of count) and 'count' (the number of observations
            that are not NaN).  NaN values are skipped; 'std' and 'sem' are
            NaN where there are fewer than two observations.
        """
        data = self.data
        if by is not None:
            names = list(data.index.names)
            if by in names:
                level = names.index(by)
            elif by in ('Subject', 'List'):
                level = ('Subject', 'List').index(by)
            elif by in (0, 1) and not isinstance(by, bool):
                level = by
            else:
                raise ValueError("by must be None, 'Subject', 'List' or the "
                                 "name of an index level of the data (%s), "
                                 "got %r" % (', '.join(repr(n) for n in names), by))
            data = data.groupby(level=level, sort=False).mean()
        count = data.count()
        std = data.std(ddof=1)
        return pd.DataFrame([data.mean(), std, std / np.sqrt(count), count],
                            index=['mean', 'std', 'sem', 'count'])

    def get_data(self):
        """
        Return a copy of the data
        """
        return self.data.copy()

    def save(self, fname, compression='zlib'):
        """
        Save method for the FriedEgg object

        The data will be saved as a 'fegg' file, which is a dictionary containing
        the elements of a FriedEgg saved using `joblib`.  The file holds no
        pandas object, so it can be read with any version of pandas that quail
        supports, whichever version wrote it: the table of results (`data`)
        is saved as a dictionary with its values (one numpy array or list per
        column), the labels and names of its index and of its columns, and
        the dtype of each column, and `quail.load` rebuilds the DataFrame.
        The key 'format_version' is the version of this layout and
        'written_by' the versions of quail, pandas, numpy and Python that
        wrote the file.  (`meta` is saved as it is.)

        Parameters
        ----------

        fname : str
            A name for the file.  If the file extension (.fegg) is not specified,
            it will be appended.

        compression : str
        options: https://joblib.readthedocs.io/en/latest/generated/joblib.dump.html

        """

        data = self.data
        if isinstance(data, pd.DataFrame):
            data = _frame_to_plain(data)

        egg = {
            'format_version' : FEGG_FORMAT_VERSION,
            'written_by' : _written_by(),
            'data' : data,
            'analysis' : self.analysis,
            'list_length' : self.list_length,
            'n_lists' : self.n_lists,
            'n_subjects' : self.n_subjects,
            'position' : self.position,
            'date_created' : self.date_created,
            'meta' : getattr(self, 'meta', None)
        }
        
        # Ensure extension is present
        if not fname.endswith('.fegg'):
            fname += '.fegg'

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            joblib.dump(egg, fname, compress=compression)
