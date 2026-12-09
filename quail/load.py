import importlib.util
import json
import re
import csv
import os
import warnings
import pandas as pd
import numpy as np
import joblib
from .egg import (Egg, FriedEgg, FEGG_FORMAT_VERSION, _is_plain_frame,
                  _frame_from_plain)
from .helpers import stack_eggs, convert_old_temporal
from ._lazy import lazy_import

# whether sqlalchemy was installed when quail was imported. sqlalchemy itself
# is imported (and, if missing, installed) when a psiTurk database is read:
# see quail/_lazy.py
HAS_SQLALCHEMY = importlib.util.find_spec('sqlalchemy') is not None

# datasets bundled with quail (see load_example_data)
EXAMPLE_DATASETS = ['automatic', 'manual', 'naturalistic', 'cmr', 'murd62', 'frfr']

# first bytes of an HDF5 file, the format of eggs saved by quail 0.2.x
_HDF5_SIGNATURE = b'\x89HDF\r\n\x1a\n'

def load(filepath, update=True):
    """
    Loads eggs, fried eggs and example data

    Parameters
    ----------
    filepath : str
        Location of an egg ('.egg') or fried egg ('.fegg') file, with or
        without the file extension, or the name of a dataset bundled with
        quail: 'automatic' (or 'example'), 'manual', 'naturalistic', 'cmr',
        'murd62' or 'frfr' (see quail.load_example_data for a description of
        each).

    update : bool
        If true, updates egg to latest format

    Returns
    ----------
    data : quail.Egg or quail.FriedEgg
        Data loaded from disk

    """

    filepath = os.fspath(filepath)

    if filepath == 'example':
        return load_example_data('automatic')
    elif filepath in EXAMPLE_DATASETS:
        return load_example_data(filepath)
    elif filepath.endswith('.egg'):
        return load_egg(filepath, update=update)
    elif filepath.endswith('.fegg'):
        return load_fegg(filepath)
    elif os.path.isfile(filepath + '.egg'):
        return load_egg(filepath + '.egg', update=update)
    elif os.path.isfile(filepath + '.fegg'):
        return load_fegg(filepath + '.fegg')
    else:
        raise ValueError("Could not load " + repr(filepath) + ": expected an "
                         "'.egg' or '.fegg' file, or one of the example "
                         "datasets: 'example', " +
                         ", ".join(repr(d) for d in EXAMPLE_DATASETS))

def _read_saved(filepath, extension, kind):
    """
    Reads the object saved in an egg or fried egg file

    Raises FileNotFoundError if there is no such file (with or without the
    extension) and ValueError if the file cannot be read.
    """
    filepath = os.fspath(filepath)
    if not os.path.isfile(filepath) and os.path.isfile(filepath + extension):
        filepath += extension
    if not os.path.isfile(filepath):
        raise FileNotFoundError("No such file: " + repr(filepath))

    with open(filepath, 'rb') as f:
        signature = f.read(len(_HDF5_SIGNATURE))
    if signature == _HDF5_SIGNATURE:
        # an HDF5 file: the format written by quail 0.2.x (needs the optional
        # packages of the "legacy" extra, installed on first use)
        from .legacy import load_legacy_egg, load_legacy_fegg
        reader = load_legacy_egg if extension == '.egg' else load_legacy_fegg
        return filepath, reader(filepath)
    # egg files are joblib (pickle) files, the format Egg.save writes: like
    # any pickle, they should only be loaded from a trusted source
    try:
        return filepath, joblib.load(filepath)
    except Exception as e:
        if _raised_in_pandas(e):
            raise ValueError(_pandas_mismatch_message(filepath, kind, e)) from e
        raise ValueError(repr(filepath) + " is not a quail " + kind +
                         " (it could not be read: " + type(e).__name__ + ": " +
                         str(e) + ")") from e

def _raised_in_pandas(error):
    """Tells whether an error of joblib.load came from unpickling a pandas object"""
    tb = error.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get('__name__') or ''
        if module == 'pandas' or module.startswith('pandas.'):
            return True
        tb = tb.tb_next
    # the compiled parts of pandas leave no Python frame
    text = type(error).__module__ + ' ' + str(error)
    return 'pandas' in text or 'StringDtype' in text

def _pandas_mismatch_message(filepath, kind, error):
    text = str(error)
    if 'StringDtype' in text:
        writer = ("it was written with pandas 3 or later (it holds text "
                  "labels or columns in the string type of pandas 3)")
    else:
        writer = ("it was written with another version of pandas (the file "
                  "does not say which)")
    return (repr(filepath) + " could not be read with the installed pandas (" +
            pd.__version__ + "): the file holds a pickled pandas object, as "
            "written by a development version of quail 0.3.0 or by pickling "
            "the " + kind + " whole, and " + writer + ". To convert it, open "
            "it once where the pandas that wrote it and quail 0.3.0 or later "
            "are installed and save it again: "
            "quail.load(path).save(path). Files that quail 0.3.0 saves hold "
            "no pandas object and can be read with every version of pandas "
            "that quail supports. (The error was " + type(error).__name__ +
            ": " + " ".join(text.split())[:300] + ")")

def _read_egg(filepath):
    """
    Reads an Egg from a file written by Egg.save (or an Egg pickled whole)
    """
    filepath, saved = _read_saved(filepath, '.egg', 'egg')
    if isinstance(saved, Egg):
        # the serial position feature was named 'Temporal' in development
        # versions of quail 0.3.0: it is converted to 'temporal'
        if isinstance(getattr(saved, 'pres', None), pd.DataFrame) and \
                isinstance(getattr(saved, 'rec', None), pd.DataFrame):
            dist_funcs = convert_old_temporal(
                [saved.pres.values.tolist()], [saved.rec.values.tolist()],
                getattr(saved, 'dist_funcs', None))
            if dist_funcs is not None:
                saved.dist_funcs = dist_funcs
            if 'Temporal' in (getattr(saved, 'feature_names', None) or []):
                names = [f for f in saved.feature_names if f != 'Temporal']
                if 'temporal' not in names:
                    names = ['temporal' if f == 'Temporal' else f
                             for f in saved.feature_names]
                saved.feature_names = names
        return saved
    if isinstance(saved, dict) and 'pres' in saved and 'rec' in saved:
        try:
            if isinstance(saved['pres'], list) and isinstance(saved['rec'], list):
                saved['dist_funcs'] = convert_old_temporal(
                    saved['pres'], saved['rec'], saved.get('dist_funcs'))
            return Egg(**saved)
        except TypeError as e:
            raise ValueError(repr(filepath) + " is not a quail egg: " + str(e)) from e
    raise ValueError(repr(filepath) + " is not a quail egg (it holds " +
                     _describe(saved) + "; an egg file holds a dictionary "
                     "with 'pres' and 'rec')")

def _convert_old_fegg(fegg):
    """
    Renames the column 'Temporal' of saved fingerprint results to 'temporal'

    Development versions of quail 0.3.0 named the serial position feature
    'Temporal'.  Results that have both columns are left as they are.
    """
    data = getattr(fegg, 'data', None)
    if (getattr(fegg, 'analysis', None) == 'fingerprint'
            and isinstance(data, pd.DataFrame)
            and 'Temporal' in list(data.columns)
            and 'temporal' not in list(data.columns)):
        fegg.data = data.rename(columns={'Temporal': 'temporal'})
    return fegg

def _describe(saved):
    if isinstance(saved, dict):
        return "a dictionary with the keys " + str(sorted(str(k) for k in saved))
    return "a " + type(saved).__name__

def load_fegg(filepath, update=True):
    """
    Loads a fried egg (analysis results) saved with FriedEgg.save

    Parameters
    ----------
    filepath : str
        Location of the fried egg file. The '.fegg' extension can be left
        out.

    update : bool
        Has no effect: a fried egg is always returned in the current form.
        Kept so that existing calls keep working.

    Returns
    ----------
    fegg : quail.FriedEgg
        The loaded fried egg

    Notes
    ----------
    Eggs and fried eggs saved by quail 0.2.x are HDF5 files, read with h5py
    and hdf5plugin (the "legacy" extra of quail). If those packages are
    missing, they are installed into the running Python environment the first
    time such a file is loaded (a line saying so is printed to standard
    error). To turn that off, call `quail.set_autoinstall(False)` or set the
    environment variable QUAIL_AUTO_INSTALL=0: a missing package then raises
    an ImportError naming the command to run, `pip install "quail[legacy]"`.
    Files saved by this version of quail need neither package.

    Fried eggs saved by quail 0.3.0 hold no pandas object: they can be read
    with any version of pandas that quail supports, whichever version wrote
    them. A file that holds a pickled DataFrame (written by a development
    version of quail 0.3.0) loads where the installed pandas can unpickle
    it; where it cannot, a ValueError says how to convert the file.

    """
    filepath, saved = _read_saved(filepath, '.fegg', 'fried egg')
    if isinstance(saved, FriedEgg):
        return _convert_old_fegg(saved)
    if isinstance(saved, dict) and 'data' in saved and 'analysis' in saved:
        saved = dict(saved)
        version = saved.pop('format_version', 1)
        saved.pop('written_by', None)
        if not isinstance(version, int) or version > FEGG_FORMAT_VERSION:
            raise ValueError(
                repr(filepath) + " was saved in version " + repr(version) +
                " of the fried egg format, by a later version of quail than "
                "this one (which reads up to version " +
                str(FEGG_FORMAT_VERSION) + "). Update quail to read it.")
        # version 2: the table is a dictionary of plain objects; version 1
        # (development versions of quail 0.3.0): the DataFrame itself
        if _is_plain_frame(saved['data']):
            try:
                saved['data'] = _frame_from_plain(saved['data'])
            except Exception as e:
                raise ValueError(repr(filepath) + " is not a quail fried egg "
                                 "(its table could not be rebuilt: " +
                                 type(e).__name__ + ": " + str(e) + ")") from e
        try:
            return _convert_old_fegg(FriedEgg(**saved))
        except TypeError as e:
            raise ValueError(repr(filepath) + " is not a quail fried egg: " + str(e)) from e
    raise ValueError(repr(filepath) + " is not a quail fried egg (it holds " +
                     _describe(saved) + "; a fried egg file holds a "
                     "dictionary with 'data' and 'analysis')")

def load_egg(filepath, update=True):
    """
    Loads an egg saved with Egg.save

    Parameters
    ----------
    filepath : str
        Location of the egg file. The '.egg' extension can be left out.

    update : bool
        If true, updates egg to latest format (the egg is rebuilt from its
        presented and recalled items; its meta data are kept)

    Returns
    ----------
    egg : quail.Egg
        The loaded egg

    Raises
    ----------
    FileNotFoundError
        If the file does not exist
    ValueError
        If the file is not a quail egg
    ImportError
        If the file was saved by quail 0.2.x and a package needed to read it
        is not installed and cannot be installed (see Notes)

    Notes
    ----------
    Eggs and fried eggs saved by quail 0.2.x are HDF5 files, read with h5py
    and hdf5plugin (the "legacy" extra of quail). If those packages are
    missing, they are installed into the running Python environment the first
    time such a file is loaded (a line saying so is printed to standard
    error). To turn that off, call `quail.set_autoinstall(False)` or set the
    environment variable QUAIL_AUTO_INSTALL=0: a missing package then raises
    an ImportError naming the command to run, `pip install "quail[legacy]"`.
    Files saved by this version of quail need neither package.

    """
    egg = _read_egg(filepath)

    if update:
        meta = getattr(egg, 'meta', None)
        date_created = getattr(egg, 'date_created', None)
        egg = egg.crack()
        if meta:
            egg.meta = meta
        # crack makes a new egg: keep the date the saved egg was created
        if date_created is not None:
            egg.date_created = date_created

    return egg

def _df_map(df, func):
    """Applies func to every cell of a DataFrame (pandas >= 2.1 or older)"""
    if hasattr(df, 'map'):
        return df.map(func)
    return df.applymap(func)

def _db2df(db, filter_func=None):
    '''
    Loads a psiTurk db file and converts it to a dataframe

    Parameters
    ----------
    db : str
        Path to a SQLite database with a `turkdemo` table: one row per
        participant, whose first column identifies the participant, whose
        `datastring` column holds the participant's data as JSON and whose
        `codeversion` column holds the version of the experiment.

    filter_func : list of functions
        Each is called with the dataframe and returns a filtered dataframe.

    Returns
    ----------
    data_frame : pandas.DataFrame
        One row per recorded trial, with one column per field of the trial
        data plus `uniqueid` and `exp_version`.
    '''
    if not os.path.isfile(db):
        raise FileNotFoundError("No such database file: " + repr(db))
    sqlalchemy = lazy_import('sqlalchemy', purpose='reading psiTurk databases')

    db_url = "sqlite:///" + db
    table_name = 'turkdemo'
    data_column_name = 'datastring'
    version_column_name = 'codeversion'

    # read the participants table
    engine = sqlalchemy.create_engine(db_url)
    try:
        metadata = sqlalchemy.MetaData()
        table = sqlalchemy.Table(table_name, metadata, autoload_with=engine)
        with engine.connect() as connection:
            rows = connection.execute(table.select()).all()
    finally:
        engine.dispose()

    # participant id (first column) -> version of the experiment
    version_dict = {row[0]: row._mapping[version_column_name] for row in rows}

    # parse each participant's datastring as json object
    # and take the 'data' sub-object
    data = [json.loads(row._mapping[data_column_name])['data'] for row in rows
            if row._mapping[data_column_name] is not None]

    # insert uniqueid field into trialdata in case it wasn't added
    # in experiment:
    for part in data:
        for record in part:
            if type(record['trialdata']) is list:
                record['trialdata'] = {record['trialdata'][0]:record['trialdata'][1]}
            record['trialdata']['uniqueid'] = record['uniqueid']

    # flatten nested list so we just have a list of the trialdata recorded
    # each time psiturk.recordTrialData(trialdata) was called.
    def isNotNumber(s):
        try:
            float(s)
            return False
        except ValueError:
            return True

    data = [record['trialdata'] for part in data for record in part]

    # filter out fields that we dont want using isNotNumber function
    filtered_data = [{k:v for (k,v) in list(part.items()) if isNotNumber(k)} for part in data]

    # Put all subjects' trial data into a dataframe object from the
    # 'pandas' python library: one option among many for analysis
    data_frame = pd.DataFrame(filtered_data)

    if len(data_frame):
        data_frame['exp_version'] = [version_dict[sub] for sub in data_frame['uniqueid']]

    if filter_func:
        for filt in filter_func:
            data_frame = filt(data_frame)
    return data_frame

# a plain decimal number (a time in a transcript): digits with an optional
# sign, fraction and exponent, but not 'nan', 'inf' or the like
_NUMBER = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')

def _read_timed_transcript(path):
    """
    Reads a transcript file in the timed format (see load_transcript)

    Returns a list of (word, onset, offset) tuples, or None if the file is
    not in the timed format.
    """
    with open(path, 'r', newline='') as f:
        rows = [row for row in csv.reader(f) if any(field.strip() for field in row)]
    timed = []
    for row in rows:
        row = [field.strip() for field in row]
        if len(row) != 3 or not _NUMBER.match(row[1]) or not _NUMBER.match(row[2]):
            return None
        timed.append((_clean_word(row[0]), float(row[1]), float(row[2])))
    return timed if timed else None

def load_transcript(path):
    """
    Loads a transcript with word times, as saved by quail.decode_speech

    Parameters
    ----------
    path : str
        Location of the transcript: a text file with one line per word,
        WORD,ONSET,OFFSET, where ONSET and OFFSET are the times at which the
        word starts and ends, in seconds from the start of the recording
        (this is the file quail.decode_speech writes next to an audio file
        when save=True, e.g. 'recall.wav.txt').  Blank lines are skipped.

    Returns
    ----------
    words : list of tuples
        One (word, onset, offset) tuple per line, in the order of the file:
        the word (str, without surrounding whitespace and quotes) and its
        onset and offset in seconds (float).  An empty file gives an empty
        list.

    Raises
    ----------
    FileNotFoundError
        If the file does not exist
    ValueError
        If the file is not in this format.  A file is in this format only if
        every line that is not blank has exactly three comma-separated
        fields of which the last two are plain numbers (e.g. 1, 1.25, 2e-1;
        not NaN or inf).  Note the ambiguity: a transcript without times
        that consists only of lines such as `APPLE,1,2` (three words on a
        line, the last two of them numbers) is read as words with times.

    Examples
    ----------
    An egg with recall times from the recordings of two lists of one
    subject (times are relative to the start of each recording, so each
    recording should start with the recall period of its list)::

        lists = [quail.decode_speech(f, save=True) for f in ['list0.wav', 'list1.wav']]
        # or, later, from the saved transcripts:
        # lists = [quail.load_transcript(f + '.txt') for f in ['list0.wav', 'list1.wav']]
        egg = quail.Egg(pres=[pres],  # pres: the items of the two lists
                        rec=[[[word for word, onset, offset in lst] for lst in lists]],
                        rec_onsets=[[[onset for word, onset, offset in lst] for lst in lists]],
                        rec_offsets=[[[offset for word, onset, offset in lst] for lst in lists]])
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError("No such transcript file: " + repr(path))
    if os.path.getsize(path) == 0:
        return []
    timed = _read_timed_transcript(path)
    if timed is None:
        with open(path, 'r') as f:
            if f.read().strip() == '':
                return []
        raise ValueError(repr(path) + " is not a transcript with word times: "
                         "every line must be WORD,ONSET,OFFSET with the "
                         "onset and offset as numbers (seconds)")
    return timed

def _load_recall_data(recpath, subid, n_lists=16, return_times=False):
    '''
    Loads one subject's transcribed recalls: a list of words for each list

    The transcript of list i is the text file recpath + subid + '/' + subid +
    '-' + str(i) + '.wav.txt' or, failing that, recpath + subid + '-' + str(i)
    + '.wav.txt'. A file with one field per row is read as one word per row.
    If a row has several comma-separated fields, the fields of that row are
    taken as the words of the list and the rest of the file is not read.
    Surrounding quotes and whitespace are removed from each word. A list with
    no transcript file gets an empty list of recalls and a warning.

    The exception is a transcript with word times, as saved by
    quail.decode_speech (see quail.load_transcript): if every row that is
    not blank has exactly three fields and the last two are plain numbers,
    each row is one word followed by its onset and offset in seconds. Note
    the ambiguity: a single row of three words of which the last two are
    numbers (APPLE,1,2) is read as one word with times.

    If return_times is True, returns (words, onsets, offsets) instead of
    words: onsets and offsets are lists shaped like words, in seconds from
    the start of each recording, with NaN for the words of a transcript
    without times.
    '''
    recalledWords = []
    onsets = []
    offsets = []
    for i in range(n_lists):
        name = subid + '-' + str(i) + '.wav.txt'
        candidates = [recpath + subid + '/' + name, recpath + name]
        path = next((c for c in candidates if os.path.isfile(c)), None)
        if path is None:
            warnings.warn('No transcript found for list ' + str(i) + ' of ' +
                          str(subid) + ' (looked for ' + ' and '.join(candidates) +
                          '). Using an empty list of recalls.')
            recalledWords.append([])
            onsets.append([])
            offsets.append([])
            continue

        timed = _read_timed_transcript(path)
        if timed is not None:
            timed = [entry for entry in timed if entry[0] != '']
            recalledWords.append([word for word, onset, offset in timed])
            onsets.append([onset for word, onset, offset in timed])
            offsets.append([offset for word, onset, offset in timed])
            continue

        words = []
        with open(path, 'r', newline='') as f:
            for row in csv.reader(f, delimiter=',', quotechar='|'):
                row = [_clean_word(field) for field in row]
                if len(row) > 1:
                    words = row
                    break
                words.extend(row)
        recalledWords.append([word for word in words if word != ''])
        onsets.append([np.nan] * len(recalledWords[-1]))
        offsets.append([np.nan] * len(recalledWords[-1]))
    if return_times:
        return recalledWords, onsets, offsets
    return recalledWords

def _clean_word(word):
    """Removes surrounding whitespace and quotes from a transcribed word"""
    word = word.strip()
    while len(word) > 1 and word[0] == word[-1] and word[0] in '"\'':
        word = word[1:-1].strip()
    return word

# answers to the question "who ran this session?" (Q1) of the sessions that
# loadEL keeps by default: the experimenters of the original study
EL_EXPERIMENTERS = ['kirsten','allison','allison\nallison','marisol', 'marisol ','marisiol', 'maddy','campbell', 'campbell field', 'kirsten\nkirsten', 'emily', 'bryan', 'armando', 'armando ortiz',
                    'maddy/lucy','paxton', 'lucy','campbell\ncampbell','madison','darya','rachael']

def loadEL(dbpath=None, recpath=None, remove_subs=None, wordpool=None, groupby=None, experiments=None,
    filters=None, experimenters=None):
    '''
    Function that loads sql files generated by autoFR Experiment

    Parameters
    ----------
    dbpath : str or list of str
        Path(s) to the psiTurk SQLite database file(s) of the experiment
        (each has a `turkdemo` table with one row per participant).  The
        trials of several files are put together.  Required.

    recpath : str
        Folder that holds the transcripts of the spoken recalls, ending
        with a path separator (the file names are appended to it as they
        are).  The transcript of list i (0 to 15) of a participant is the
        text file `<id>/<id>-<i>.wav.txt` or `<id>-<i>.wav.txt` in this
        folder, where `<id>` is the participant's `uniqueid` in the
        database; it holds the recalled words separated by commas or one
        per row.  A list without a transcript gets no recalls (and a
        warning).  Required.

    remove_subs : list of str or None
        `uniqueid` of participants to leave out.  Default is None.

    wordpool : str
        Path to a CSV file of the stimulus words with the columns WORD,
        CATEGORY and SIZE (such as quail/data/cut_wordpool.csv), from which
        the category and size features of the presented words are taken.
        Required.

    groupby : dict or None
        {'exp_version': [versions of egg 1, versions of egg 2, ...]}, where
        each entry is one version of the experiment (the `codeversion` of
        the database) or a list of versions: one egg is returned per entry,
        holding the participants of those versions.  Participants of other
        versions are left out.  None (default) returns a single egg.

    experiments : list of str
        Versions of the experiment (`codeversion` in the database) to load.
        Required.

    filters : list of functions or None
        Further filters for the table of trials: each is called with the
        trials as a pandas DataFrame (one row per recorded trial) and
        returns the DataFrame to keep.  They are applied after the built-in
        filters (experimenters and experiments).  Default is None.

    experimenters : list of str or None
        Sessions are kept only if the answer to the first question of the
        session's questionnaire (Q1, the name of the experimenter) is one of
        these names.  The answer is compared in lower case, exactly as
        typed otherwise (spaces and line breaks included), so give names in
        lower case.  None (default) uses quail.load.EL_EXPERIMENTERS, the
        experimenters of the original study, as before this argument
        existed.

    Returns
    ----------
    eggs : quail.Egg or list of quail.Egg
        One egg (a list of eggs if `groupby` has more than one entry) with
        the participants who completed all 16 lists.  Presented items have
        the features 'color' (red, green, blue), 'location' (top, left; in
        percent of the screen), 'category', 'size', 'wordLength' and
        'firstLetter'; recalled words that were presented on their list
        have the features of the presented word.  `egg.meta['ids']` lists
        the `uniqueid` of the participants, in order.

    Notes
    ----------
    Recall times are not loaded: the eggs have no rec_onsets or rec_offsets,
    even if the transcripts hold word times.

    sqlalchemy (the "efficient-learning" extra of quail) is not imported
    until a database is read. If it is missing, it is installed into the
    running Python environment at that point (a line saying so is printed to
    standard error). To turn that off, call `quail.set_autoinstall(False)` or
    set the environment variable QUAIL_AUTO_INSTALL=0: a missing package then
    raises an ImportError naming the command to run,
    `pip install "quail[efficient-learning]"`.
    '''

    assert (dbpath is not None), "You must specify a db file or files."
    assert (recpath is not None), "You must specify a recall folder."
    assert (wordpool is not None), "You must specify a wordpool file."
    assert (experiments is not None), "You must specify a list of experiments"

    if experimenters is None:
        experimenters = EL_EXPERIMENTERS
    elif isinstance(experimenters, (str, bytes)):
        experimenters = [experimenters]
    experimenters = [str(name).lower() for name in experimenters]

    ############################################################################
    # subfunctions #############################################################

    def db2df(db, filter_func=None):
        return _db2df(db, filter_func=filter_func)

    # custom filter to clean db file
    def experimenter_filter(data_frame):
        data=[]
        indexes=[]
        for line in data_frame.iterrows():
            try:
                if json.loads(line[1]['responses'])['Q1'].lower() in experimenters:
                    delete = False
                else:
                    delete = True
            except:
                pass

            if delete:
                indexes.append(line[0])

        return data_frame.drop(indexes)

    def adaptive_filter(data_frame):
        data=[]
        indexes=[]
        subjcb={}
        for line in data_frame.iterrows():
            try:
                if 'Q2' in json.loads(line[1]['responses']):
                    delete = False
                else:
                    delete = False
            except:
                pass

            if delete:
                indexes.append(line[0])
        return data_frame.drop(indexes)

    def experiments_filter(data_frame):
        indexes=[]
        for line in data_frame.iterrows():
            try:
                if line[1]['exp_version'] in experiments:
                    delete = False
                else:
                    delete = True
            except:
                pass

            if delete:
                indexes.append(line[0])
        return data_frame.drop(indexes)


    # this function takes the data frame and returns subject specific data based on the subid variable
    def filterData(data_frame,subid):
        filtered_stim_data = data_frame[data_frame['stimulus'].notnull() & data_frame['listNumber'].notnull()]
        filtered_stim_data = filtered_stim_data[filtered_stim_data['trial_type']=='single-stim']
        filtered_stim_data =  filtered_stim_data[filtered_stim_data['uniqueid']==subid]
        return filtered_stim_data

    def createStimDict(data):
        stimDict = []
        for index, row in data.iterrows():
            try:
                stimDict.append({
                        'text': str(re.findall('>(.+)<',row['stimulus'])[0]),
                        'color' : { 'r' : int(re.findall(r'rgb\((.+)\)',row['stimulus'])[0].split(',')[0]),
                                   'g' : int(re.findall(r'rgb\((.+)\)',row['stimulus'])[0].split(',')[1]),
                                   'b' : int(re.findall(r'rgb\((.+)\)',row['stimulus'])[0].split(',')[2])
                                   },
                        'location' : {
                            'top': float(re.findall(r'top:(.+)\%;', row['stimulus'])[0]),
                            'left' : float(re.findall(r'left:(.+)\%', row['stimulus'])[0])
                            },
                        'category' : wordpool['CATEGORY'].iloc[list(wordpool['WORD'].values).index(str(re.findall('>(.+)<',row['stimulus'])[0]))],
                        'size' : wordpool['SIZE'].iloc[list(wordpool['WORD'].values).index(str(re.findall('>(.+)<',row['stimulus'])[0]))],
                        'wordLength' : len(str(re.findall('>(.+)<',row['stimulus'])[0])),
                        'firstLetter' : str(re.findall('>(.+)<',row['stimulus'])[0])[0],
                        'listnum' : row['listNumber']
                    })
            except:
                stimDict.append({
                        'text': str(re.findall('>(.+)<',row['stimulus'])[0]),
                        'color' : { 'r' : 0,
                                   'g' : 0,
                                   'b' : 0
                                   },
                        'location' : {
                            'top': 50,
                            'left' : 50
                            },
                        'category' : wordpool['CATEGORY'].iloc[list(wordpool['WORD'].values).index(str(re.findall('>(.+)<',row['stimulus'])[0]))],
                        'size' : wordpool['SIZE'].iloc[list(wordpool['WORD'].values).index(str(re.findall('>(.+)<',row['stimulus'])[0]))],
                        'wordLength' : len(str(re.findall('>(.+)<',row['stimulus'])[0])),
                        'firstLetter' : str(re.findall('>(.+)<',row['stimulus'])[0])[0],
                        'listnum' : row['listNumber']
                    })
        return stimDict

    # this function loads in the recall data into an array of arrays, where each array represents a list of words
    def loadRecallData(subid):
        return _load_recall_data(recpath, subid, n_lists=16)

    # this function computes accuracy for a series of lists
    def computeListAcc(stimDict,recalledWords):
        accVec = []
        for i in range(0,16):
            stim = [stim['text'] for stim in stimDict if stim['listnum']==i]
            recalled= recalledWords[i]

            acc = 0
            tmpstim = stim[:]
            for word in recalled:
                if word in tmpstim:
                    tmpstim.remove(word)
                    acc+=1
            accVec.append(acc/len(stim))
        return accVec

    def getFeatures(stimDict):
        stimDict_copy = stimDict[:]
        for item in stimDict_copy:
            item['location'] = [item['location']['top'], item['location']['left']]
            item['color'] = [item['color']['r'], item['color']['g'], item['color']['b']]
            item.pop('text', None)
            item.pop('listnum', None)
        stimDict_copy = [stimDict_copy[i:i+16] for i in range(0, len(stimDict_copy), 16)]
        return stimDict_copy

    ############################################################################
    # main program #############################################################

    # if its not a list, make it one
    if type(dbpath) is not list:
        dbpath = [dbpath]

    # read in stimulus library
    wordpool = pd.read_csv(wordpool)

    # add custom filters
    if filters:
        filter_func = [adaptive_filter, experimenter_filter, experiments_filter] + filters
    else:
        filter_func = [adaptive_filter, experimenter_filter, experiments_filter]

    # load in dbs and convert to df, and filter
    dfs = [db2df(db, filter_func=filter_func) for db in dbpath]

    # concatenate the db files
    df = pd.concat(dfs)

    # subjects who have completed the exp
    subids = list(df[df['listNumber']==15]['uniqueid'].unique())

    # remove problematic subjects
    if remove_subs:
        for sub in remove_subs:
            try:
                subids.remove(sub)
            except:
                print('Could not find subject: ' + sub + ', skipping...')

    # set up data structure to load in subjects
    if groupby:
        pres = [[] for i in range(len(groupby['exp_version']))]
        rec = [[] for i in range(len(groupby['exp_version']))]
        features = [[] for i in range(len(groupby['exp_version']))]
        subs = [[] for i in range(len(groupby['exp_version']))]

        # make each groupby item a list
        groupby = [exp if type(exp) is list else [exp] for exp in groupby['exp_version']]

    else:
        pres = [[]]
        rec = [[]]
        features = [[]]
        subs = [[]]

    # for each subject that completed the experiment
    for idx,sub in enumerate(subids):

        # get the subjects data
        filteredStimData = filterData(df,sub)

        if filteredStimData['exp_version'].values[0] in experiments:

            # create stim dict
            stimDict = createStimDict(filteredStimData)

            sub_data = pd.DataFrame(stimDict)
            sub_data['subject']=idx
            sub_data['experiment']=filteredStimData['exp_version'].values[0]
            sub_data = sub_data[['experiment','subject','listnum','text','category','color','location','firstLetter','size','wordLength']]

            # get features from stim dict
            feats = getFeatures(stimDict)

            # load in the recall data
            recalledWords = loadRecallData(sub)

            # get experiment version
            exp_version = filteredStimData['exp_version'].values[0]

            # find the idx of the experiment for this subjects
            if groupby:
                exp_idx = list(np.where([exp_version in item for item in groupby])[0])
            else:
                exp_idx = [0]

            if exp_idx != []:
                pres[exp_idx[0]].append([list(sub_data[sub_data['listnum']==lst]['text'].values) for lst in sub_data['listnum'].unique()])
                rec[exp_idx[0]].append(recalledWords)
                features[exp_idx[0]].append(feats)
                subs[exp_idx[0]].append(sub)

    eggs = [Egg(pres=ipres, rec=irec, features=ifeatures, meta={'ids' : isub}) for ipres,irec,ifeatures,isub in zip(pres, rec, features, subs)]

    # map feature dictionaries in pres df to rec df
    def checkword(x):
        if x is None:
            return x
        else:
            try:
                return stim_dict[x['item']]
            except:
                return x

    # convert utf-8 bytes type to string
    def update_types(egg):
        featlist = list(egg.pres.loc[0].loc[0].values.tolist()[0].keys())
        def update1df(df):
            for sub in range(egg.n_subjects):
                for liszt in range(egg.n_lists):
                    for item in range(len(df.loc[sub].loc[liszt].values.tolist())):
                        for feat in featlist:
                            if feat in df.loc[sub].loc[liszt].values.tolist()[item].keys():
                                if isinstance(df.loc[sub].loc[liszt].values.tolist()[item][feat], np.bytes_):
                                    try:
                                        df.loc[sub].loc[liszt].values.tolist()[item][feat] = str(df.loc[sub].loc[liszt].values.tolist()[item][feat], 'utf-8')
                                    except:
                                        print("Subject " + str(sub) + ", list " + str(liszt) + ", item " + str(item) + ", feature " + str(feat) + ": Could not convert type " + str(type(egg.rec.loc[sub].loc[liszt].values.tolist()[item][feat])) + " to string.")
        update1df(egg.pres)
        update1df(egg.rec)

    for egg in eggs:
        update_types(egg)
        old_meta = egg.meta
        temp_eggs = [egg]

        for i in range(egg.n_subjects):
            e = egg.crack(subjects=[i])
            stim = e.pres.values.ravel()
            stim_dict = {str(x['item']) : {k:v for k, v in iter(x.items())} for x in stim}

            e.rec = _df_map(e.rec, checkword)
            temp_eggs.append(e)

        edited_egg = stack_eggs(temp_eggs)
        mapped_egg = edited_egg.crack(subjects=[i for i in range(egg.n_subjects,egg.n_subjects*2)])
        mapped_egg.meta = old_meta
        eggs[eggs.index(egg)] = mapped_egg

    if len(eggs)>1:
        return eggs
    else:
        return eggs[0]

def load_example_data(dataset='automatic'):
    """
    Loads example data

    The automatic and manual example data are eggs containing 30 subjects who completed a free
    recall experiment as described here: https://psyarxiv.com/psh48/. The subjects
    studied 8 lists of 16 words each and then performed a free recall test.

    The naturalistic example data is the data of Heusser, Fitzpatrick & Manning (2021),
    "Geometric models reveal behavioural and neural signatures of transforming naturalistic
    experiences into episodic memories", Nature Human Behaviour, 5, 905-919,
    https://doi.org/10.1038/s41562-021-01051-6: 17 subjects who watched and then verbally
    recounted the first episode of the BBC series Sherlock (the experiment of Chen et al.,
    2017, Nature Neuroscience, https://doi.org/10.1038/nn.4450). A topic model fit to
    annotations of the video's scenes turned the video and each subject's recall into
    topic vectors, and a hidden Markov model segmented them into events: 30 video events
    and, per subject, between 10 and 29 recall events (the files video_events.npy and
    recall_events.npy of https://github.com/ContextLab/sherlock-topic-model-paper at
    commit 81f90b8). Each subject has one list: the presented items are the 30 video
    events ('item' and 'temporal' = the event's index, 'topics' = its 100-dimensional
    topic vector) and the recalled items are the subject's recall events, in order
    ('topics' = the recall event's topic vector; 'item' and 'temporal' = the index of the
    video event it matches best, the largest correlation, the paper's rule). The distance
    function of 'topics' is 'correlation', as in the paper, so that
    `egg.analyze('spc', match='best', features=['topics'])` reproduces its analyses.
    `egg.meta` holds the reference and the source.

    The cmr example data contains behavioral data from Polyn, Norman & Kahana (2009),
    "A Context Maintenance and Retrieval Model of Organizational Processes in Free Recall",
    Psychological Review, Vol. 116 (1), 129-156. The dataset contains 45 subjects who
    studied lists of 24 words each using a size or an animacy encoding task.
    There are three kinds of list (the feature 'Condition'): 'Control size' (every
    word judged for size), 'Control animacy' (every word judged for animacy) and
    'Shift' (the task changed within the list). The items are words; their features
    are 'Task' ('Size' or 'Animacy'), 'Wordpool index' (index of the word in the
    original wordpool), 'Condition' and 'temporal' (serial position, from 0).

    The murd62 example data contains behavioral data from Murdock (1962), "The serial
    position effect of free recall", Journal of Experimental Psychology, 64(5), 482-488.
    The dataset contains 7200 trials across 6 experimental conditions varying in list
    length (10, 15, 20, 30, or 40 items) and presentation rate (1 or 2 seconds per item).
    Conditions: LL10-2s, LL15-2s, LL20-1s, LL20-2s, LL30-1s, LL40-1s.
    The items are numbers (the words themselves are not part of the data); their
    features are 'List length', 'Rate' (seconds per item), 'Condition' (e.g.
    'LL10-2s') and 'temporal' (serial position, from 0).

    The frfr example data is the data of Manning, Whitaker, Fitzpatrick, Lee, Frantz,
    Bollinger, Romanova, Field & Heusser (2023), "Feature and order manipulations in a free
    recall task affect memory for current and future lists", PsyArXiv,
    https://doi.org/10.31234/osf.io/erzfp (the data of
    https://github.com/ContextLab/FRFR-analyses). 452 subjects in 11 conditions each studied
    and recalled 16 lists of 16 words. The items are words, with the features of the
    'automatic' data: 'category' (e.g. 'FRUITS'), 'size' ('small' or 'large'),
    'firstLetter', 'wordLength', 'color' (RGB) and 'location' (onscreen position), and
    'temporal' (serial position, from 0; for a recalled word that was not on the list,
    NaN). `egg.meta['condition']` holds each subject's condition, named as in the paper:
    'feature-rich', 'reduced', 'reduced (early)', 'reduced (late)', 'category', 'size',
    'length', 'first letter', 'color', 'location' or 'adaptive'. `egg.meta['listgroup']`
    holds a label for each list of each subject: 'early' (lists 1-8) or 'late' (lists
    9-16), and in the adaptive condition 'init', 'random', 'destabilize' or 'stabilize'.
    To analyze each subject's lists by label, pass the labels on:
    `egg.analyze('spc', listgroup=egg.meta['listgroup'])`. Subjects can be grouped by
    condition with `subjgroup=egg.meta['condition']` as well, except in the adaptive
    condition, whose subjects got the batches of lists in different orders.

    Parameters
    ----------
    dataset : str
        The dataset to load. Can be 'automatic', 'manual', 'naturalistic', 'cmr', 'murd62',
        or 'frfr'. The free recall audio recordings for the 'automatic' dataset was transcribed
        by Google Cloud Speech and the 'manual' dataset was transcribed by humans. The
        'naturalistic' dataset is from Heusser, Fitzpatrick & Manning (2021) (recalls
        transcribed by humans and transformed as described above). The 'cmr' dataset is
        from Polyn, Norman & Kahana (2009). The 'murd62' dataset is from Murdock (1962). The
        'frfr' dataset is from Manning et al. (2023).

    Returns
    ----------
    data : quail.Egg
        Example data
    """

    if dataset not in EXAMPLE_DATASETS:
        raise ValueError("Dataset can only be automatic, manual, naturalistic, "
                         "cmr, murd62, or frfr (got " + repr(dataset) + ")")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                        dataset + '.egg')
    return _read_egg(path).crack()
