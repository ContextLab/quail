import csv
import importlib.util
import os
import json
import pickle
import string
import time
import warnings

from ._lazy import lazy_import

# whether openai-whisper was installed when quail was imported. whisper itself
# is imported (and, if missing, installed) by decode_speech when the first
# file needs decoding: see quail/_lazy.py
HAS_WHISPER = importlib.util.find_spec('whisper') is not None

# audio file extensions that are decoded (matched without regard to case)
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac")

# characters removed from the start and end of each decoded word
_PUNCTUATION = string.punctuation + string.whitespace + '‘’“”…¿¡'


def _clean_word(word):
    """
    Upper-cases a decoded word and removes surrounding whitespace and
    punctuation (punctuation inside a word, as in DON'T, is kept)
    """
    return word.strip(_PUNCTUATION).upper()


def _is_audio(filename):
    return filename.lower().endswith(AUDIO_EXTENSIONS)


def _parse_result(result):
    """
    Turns a Whisper result dictionary into a list of (WORD, ONSET, OFFSET)
    tuples: cleaned upper-case words and times in seconds, rounded to
    milliseconds (the precision of the saved transcript)
    """
    parsed = []
    for segment in result['segments']:
        # Ensure words are available
        if 'words' in segment:
            candidates = [(w['word'], w['start'], w['end'])
                          for w in segment['words']]
        else:
            # Fallback if no word level timestamps (shouldn't happen with word_timestamps=True)
            # Timestamps will be approximate segment level
            candidates = [(t_word, segment['start'], segment['end'])
                          for t_word in segment['text'].split()]
        for word, onset, offset in candidates:
            word = _clean_word(word)
            if word:
                parsed.append((word, round(float(onset), 3), round(float(offset), 3)))
    return parsed


def _write_transcript(path, words):
    """Writes (WORD, ONSET, OFFSET) tuples as one WORD,ONSET,OFFSET line each"""
    with open(path, 'w', newline='') as tfile:
        writer = csv.writer(tfile, lineterminator='\n')
        for word, onset, offset in words:
            writer.writerow([word, '%.3f' % onset, '%.3f' % offset])


def _load_saved(f, return_raw):
    """
    The result saved for audio file f by an earlier call with save=True, or
    None if there is none (or it cannot be used)
    """
    from .load import load_transcript

    # Only plain-data files are ever read back: the transcript (text) and
    # the raw result (JSON).  The pickle written for backward compatibility
    # is never loaded, because unpickling a file that happens to sit next
    # to an audio file could run code from it.
    if not return_raw:
        if not os.path.isfile(f + '.txt'):
            return None
        try:
            return load_transcript(f + '.txt')
        except ValueError:
            # not a WORD,ONSET,OFFSET file (e.g. plain text saved by an
            # older version): decode again
            return None
    if not os.path.isfile(f + '.json'):
        return None
    try:
        with open(f + '.json', 'r') as jfile:
            return json.load(jfile)
    except ValueError:
        return None


def _jsonable(value):
    """numpy scalars and arrays in a Whisper result, as plain Python values"""
    if hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError('cannot save %r as JSON' % type(value))


def decode_speech(path, model_size='base', save=False, return_raw=False,
                  return_dict=False, overwrite=False, **kwargs):
    """
    Decode speech for a file or folder and return results using OpenAI Whisper.

    If an audio file has already been decoded and saved (see `save`), it is
    not decoded again: the saved results are read and returned, whatever
    model and options they were made with.  Pass overwrite=True to decode
    again.

    Parameters
    ----------
    path : str
        Path to an audio file (.wav, .mp3, .m4a or .flac, in upper or lower
        case), or a folder of audio files.

    model_size : str
        Whisper model size: 'tiny', 'base', 'small', 'medium', 'large'.
        Default is 'base'.

    save : boolean
        False by default. If True, three files are written next to each
        audio file that is decoded: the transcript, <audio file>.txt, and
        the full Whisper result dictionary, as <audio file>.json and as
        <audio file>.p (a pickle, as earlier versions wrote; quail never
        reads it back).  The transcript
        is a text file with one line per decoded word, in the order spoken:
        WORD,ONSET,OFFSET, where ONSET and OFFSET are in seconds from the
        start of the audio file, with 3 decimals (e.g. ROSE,1.240,1.800).
        It is empty if no words were decoded.  quail.load_transcript reads
        it.

    return_raw : boolean
        If True, returns the full Whisper result dictionary.
        If False (default), returns a list of (WORD, ONSET, OFFSET) tuples.

    overwrite : boolean
        What to do with an audio file whose saved result already exists
        (<audio file>.txt, or <audio file>.json if return_raw is True).  If
        False (default), the file is not decoded: the result is read from
        the saved file,
        so that corrections made by hand to the transcript are kept, and
        model_size and ``**kwargs`` have no effect for that file; the Whisper
        model is not even loaded if no file needs decoding.  If True, the
        file is decoded again (and, if save is True, the saved files are
        replaced).

    return_dict : boolean
        If True, returns a dictionary with the path of each decoded file as
        the key and its result as the value, in sorted order of file name.
        Default is False.

    **kwargs : dict
        Additional arguments passed to whisper.transcribe (e.g. language).

    Returns
    ----------
    words : list of tuples, list of lists of tuples, or dict
        For one audio file, the result for that file: a list with one
        (WORD, ONSET, OFFSET) tuple per decoded word, in the order spoken,
        where WORD is the upper-case word (str) without surrounding
        punctuation and ONSET and OFFSET are the times (float) at which the
        word starts and ends, in seconds from the start of the audio file,
        rounded to milliseconds (or, if return_raw is True, the Whisper
        result dictionary).  The text, onsets and offsets are always
        returned together; to separate them:
        `words, onsets, offsets = zip(*result)` (for a result that is not
        empty).

        For a folder, a list with one such result per audio file, in sorted
        order of file name. (A folder holding a single audio file gives that
        file's result on its own, and a folder with no audio files gives an
        empty list.)

        If return_dict is True, a dictionary {file path: result} in both
        cases.

    Raises
    ----------
    FileNotFoundError
        If path does not exist.
    ValueError
        If path is neither an audio file nor a folder.
    RuntimeError
        If a file cannot be decoded. The message names the file.
    ImportError
        If a file needs decoding, openai-whisper is not installed and it
        cannot be installed (see Notes).

    Notes
    ----------
    openai-whisper (the "speech-decoding" extra of quail; it brings PyTorch,
    a download of about 2 GB) is not imported until a file needs decoding.
    If it is missing, it is installed into the running Python environment at
    that point (a line saying so is printed to standard error). To turn that
    off, call `quail.set_autoinstall(False)` or set the environment variable
    QUAIL_AUTO_INSTALL=0: a missing package then raises an ImportError naming
    the command to run, `pip install "quail[speech-decoding]"`.
    """

    path = os.fspath(path)

    # make a list of files
    if os.path.isdir(path):
        files = [os.path.join(path, filename)
                 for filename in sorted(os.listdir(path)) if _is_audio(filename)]
        if not files:
            warnings.warn('No audio files (' + ', '.join(AUDIO_EXTENSIONS) +
                          ') found in ' + path)
    elif _is_audio(path):
        if not os.path.isfile(path):
            raise FileNotFoundError("No such audio file: " + path)
        files = [path]
    elif not os.path.exists(path):
        raise FileNotFoundError("No such file or directory: " + path)
    else:
        raise ValueError("Path must be an audio file (" +
                         ", ".join(AUDIO_EXTENSIONS) +
                         ") or directory of audio files.")

    # the model is loaded when the first file that needs decoding is reached
    model = None

    # initialize results
    results = []

    # loop over files
    for i, f in enumerate(files):
        if not overwrite:
            saved = _load_saved(f, return_raw)
            if saved is not None:
                print('Using the saved results for file ' + str(i+1) + ' of ' +
                      str(len(files)) + f": {f} (overwrite=True decodes it again)")
                results.append(saved)
                continue

        if model is None:
            whisper = lazy_import('whisper', purpose='decoding speech')
            print(f"Loading Whisper model: {model_size}...")
            model = whisper.load_model(model_size)
            print("Model loaded.")

        print('Decoding file ' + str(i+1) + ' of ' + str(len(files)) + f": {f}")
        start = time.time()

        # Decode
        # Whisper expects path or array. Path is fine.
        # word_timestamps=True needed for offsets
        try:
            result = model.transcribe(f, word_timestamps=True, **kwargs)
        except Exception as e:
            raise RuntimeError(f"Could not decode {f}: {e}") from e

        # (WORD, ONSET, OFFSET) tuples
        words = _parse_result(result)

        # Save
        if save:
            # save the raw result: as JSON (the copy that is read back) and
            # as a pickle (as earlier versions did; never read by quail)
            with open(f + ".json", "w") as jfile:
                json.dump(result, jfile, default=_jsonable)
            with open(f + ".p", "wb") as pfile:
                pickle.dump(result, pfile)

            # save the transcript: one WORD,ONSET,OFFSET line per word
            _write_transcript(f + '.txt', words)

        results.append(result if return_raw else words)

        print('Finished in ' + str(round(time.time()-start,2)) + ' seconds.')

    if return_dict:
        return dict(zip(files, results))
    elif len(results) == 1:
        return results[0]
    else:
        return results
