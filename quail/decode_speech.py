import os
import pickle
import string
import time
import warnings
import pandas as pd

# optional imports for speech decoding
try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False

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


def decode_speech(path, model_size='base', save=False, return_raw=False,
                  return_dict=False, **kwargs):
    """
    Decode speech for a file or folder and return results using OpenAI Whisper.

    Parameters
    ----------
    path : str
        Path to an audio file (.wav, .mp3, .m4a or .flac, in upper or lower
        case), or a folder of audio files.

    model_size : str
        Whisper model size: 'tiny', 'base', 'small', 'medium', 'large'.
        Default is 'base'.

    save : boolean
        False by default. If true, saves results object (pickle) and text transcript.

    return_raw : boolean
        If True, returns the full Whisper result dictionary.
        If False (default), returns a list of (WORD, START, END) tuples.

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
        (WORD, START, END) tuple per decoded word, in the order spoken, where
        WORD is the upper-case word without surrounding punctuation and START
        and END are its onset and offset in seconds from the start of the
        file (or, if return_raw is True, the Whisper result dictionary).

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
    """

    if not HAS_WHISPER:
        raise ImportError("openai-whisper not installed. pip install openai-whisper")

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

    # Load model
    print(f"Loading Whisper model: {model_size}...")
    model = whisper.load_model(model_size)
    print("Model loaded.")

    # initialize results
    results = []

    # loop over files
    for i, f in enumerate(files):
        print('Decoding file ' + str(i+1) + ' of ' + str(len(files)) + f": {f}")
        start = time.time()

        # Decode
        # Whisper expects path or array. Path is fine.
        # word_timestamps=True needed for offsets
        try:
            result = model.transcribe(f, word_timestamps=True, **kwargs)
        except Exception as e:
            raise RuntimeError(f"Could not decode {f}: {e}") from e

        if return_raw:
            parsed = result
        else:
            # Parse into (WORD, START, END) format matching Quail legacy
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
                        parsed.append((word, onset, offset))

        # Save
        if save:
            # save raw pickle
            with open(f + ".p", "wb") as pfile:
                pickle.dump(result, pfile)

            # save text
            if not return_raw:
                 pd.DataFrame(parsed).to_csv(f + '.txt', header=False, index=False)
            else:
                with open(f + '.txt', 'w') as tfile:
                    tfile.write(result['text'])

        results.append(parsed)

        print('Finished in ' + str(round(time.time()-start,2)) + ' seconds.')

    if return_dict:
        return dict(zip(files, results))
    elif len(results) == 1:
        return results[0]
    else:
        return results
