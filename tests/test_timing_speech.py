"""Word times from speech decoding: the saved transcript, reuse of saved
results, reading transcripts, and eggs with recall times made from them.

The decoding tests use real audio (data/sample.wav) and the real Whisper
'tiny' model."""
import json
import os
import pickle
import re
import shutil
import subprocess
import time
import warnings

import numpy as np
import pytest

import quail
from quail.load import _load_recall_data

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'data', 'sample.wav')
SAMPLE_DURATION = 61.86  # seconds (ffprobe)
LINE = re.compile(r'^[^,\s]+,\d+\.\d{3},\d+\.\d{3}$')
OPTS = dict(fp16=False, temperature=0)

needs_whisper = pytest.mark.skipif(
    not quail.decode_speech.__globals__['HAS_WHISPER'] or not os.path.exists(SAMPLE),
    reason='needs openai-whisper and data/sample.wav')


# reading transcripts (no audio needed) ----------------------------------------

def test_load_transcript(tmp_path):
    path = tmp_path / 'list0.wav.txt'
    path.write_text('ROSE,1.240,1.800\nCARNATION,2.000,2.960\n\n"ICE-CREAM", 10 , 11.5\n')
    assert quail.load_transcript(str(path)) == [('ROSE', 1.24, 1.8),
                                                ('CARNATION', 2.0, 2.96),
                                                ('ICE-CREAM', 10.0, 11.5)]
    # a path object works too
    assert quail.load_transcript(path)[0] == ('ROSE', 1.24, 1.8)
    for word, onset, offset in quail.load_transcript(path):
        assert isinstance(word, str) and type(onset) is float and type(offset) is float


def test_load_transcript_empty_file(tmp_path):
    path = tmp_path / 'silence.wav.txt'
    path.write_text('')
    assert quail.load_transcript(str(path)) == []
    path.write_text('\n\n')
    assert quail.load_transcript(str(path)) == []


@pytest.mark.parametrize('text', [
    'ROSE\nCARNATION\n',                    # one word per line
    'ROSE,CARNATION,TULIP\n',               # the words of a list on one line
    'ROSE,1.0,1.5\nCARNATION\n',            # not every line has times
    'ROSE,1.0,1.5,0.9\n',                   # four fields
    'ROSE,1.0\n',                           # two fields
    'ROSE,NAN,INF\n',                       # NAN and INF are words, not times
    'rose and carnation and tulip\n',       # plain text
])
def test_load_transcript_rejects_files_without_times(tmp_path, text):
    path = tmp_path / 'untimed.txt'
    path.write_text(text)
    with pytest.raises(ValueError, match='not a transcript with word times'):
        quail.load_transcript(str(path))


def test_load_transcript_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match='absent.txt'):
        quail.load_transcript(str(tmp_path / 'absent.txt'))


def test_recall_reader_recognizes_timed_transcripts(tmp_path):
    folder = str(tmp_path) + os.sep
    files = {
        0: 'ROSE,1.240,1.800\nCARNATION,2.000,2.960\nTULIP,5.100,5.900\n',  # timed
        1: 'DOG\nCAT\n',                                                    # one word per line
        2: 'OAK,ELM,ASH\n',                                                 # words on one line
        3: '',                                                              # nothing recalled
        4: 'TIGER,0.500,1.000\n',                                           # timed, one word
        5: 'NINE,NAN,INF\n',                                                # three words
    }
    for i, text in files.items():
        with open(folder + 'sub1-' + str(i) + '.wav.txt', 'w') as f:
            f.write(text)
    expected = [['ROSE', 'CARNATION', 'TULIP'], ['DOG', 'CAT'], ['OAK', 'ELM', 'ASH'],
                [], ['TIGER'], ['NINE', 'NAN', 'INF']]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert _load_recall_data(folder, 'sub1', n_lists=6) == expected
        words, onsets, offsets = _load_recall_data(folder, 'sub1', n_lists=6,
                                                   return_times=True)
    assert words == expected
    assert onsets[0] == [1.24, 2.0, 5.1] and offsets[0] == [1.8, 2.96, 5.9]
    assert onsets[4] == [0.5] and offsets[4] == [1.0]
    assert onsets[3] == [] and offsets[3] == []
    for i in (1, 2, 5):
        assert len(onsets[i]) == len(words[i]) == len(offsets[i])
        assert all(np.isnan(t) for t in onsets[i] + offsets[i])

    # the three lists fit straight into an egg
    egg = quail.Egg(pres=[[['ROSE', 'TULIP', 'CARNATION'], ['DOG', 'CAT', 'COW'],
                           ['OAK', 'ELM', 'ASH'], ['A', 'B', 'C'],
                           ['LION', 'TIGER', 'BEAR'], ['ONE', 'NINE', 'TEN']]],
                    rec=[words], rec_onsets=[onsets], rec_offsets=[offsets])
    irt = egg.analyze('irt').data
    np.testing.assert_allclose(irt.loc[(0, 0)].values, [0.76, 3.1], atol=1e-12)
    assert np.isnan(irt.loc[(0, 1)].values).all()


def test_recall_reader_missing_list_with_times(tmp_path):
    folder = str(tmp_path) + os.sep
    with open(folder + 'sub2-1.wav.txt', 'w') as f:
        f.write('TIGER,0.500,1.000\n')
    with pytest.warns(UserWarning, match=r'sub2-0\.wav\.txt'):
        words, onsets, offsets = _load_recall_data(folder, 'sub2', n_lists=2,
                                                   return_times=True)
    assert words == [[], ['TIGER']] and onsets == [[], [0.5]] and offsets == [[], [1.0]]


# decoding --------------------------------------------------------------------

@pytest.fixture(scope='module')
def saved(tmp_path_factory):
    """data/sample.wav decoded once with save=True, in its own folder"""
    folder = tmp_path_factory.mktemp('saved')
    audio = str(folder / 'sample.wav')
    shutil.copy(SAMPLE, audio)
    result = quail.decode_speech(audio, model_size='tiny', save=True, **OPTS)
    return audio, result


@needs_whisper
def test_result_is_word_onset_offset_tuples(saved):
    audio, result = saved
    assert isinstance(result, list) and len(result) >= 8
    for entry in result:
        assert isinstance(entry, tuple) and len(entry) == 3
        word, onset, offset = entry
        assert isinstance(word, str) and word == word.upper() and word.strip() == word
        assert type(onset) is float and type(offset) is float
        # seconds from the start of the file, to the millisecond
        assert 0 <= onset < offset <= SAMPLE_DURATION
        assert onset == round(onset, 3) and offset == round(offset, 3)
    words = [w for w, on, off in result]
    assert words.index('ROSE') < words.index('TIGER') < words.index('DONKEY')


@needs_whisper
def test_saved_transcript_has_one_word_onset_offset_line_per_word(saved):
    audio, result = saved
    assert os.path.isfile(audio + '.p') and os.path.isfile(audio + '.txt')
    with open(audio + '.txt') as f:
        lines = f.read().splitlines()
    assert len(lines) == len(result)
    for line, (word, onset, offset) in zip(lines, result):
        assert LINE.match(line), line
        assert line == '%s,%.3f,%.3f' % (word, onset, offset)
    # reading the file gives back exactly what decode_speech returned
    assert quail.load_transcript(audio + '.txt') == result


@needs_whisper
def test_saved_results_are_reused_without_loading_a_model(saved, capsys):
    audio, result = saved
    # no Whisper model has this name: loading it fails (see the last check),
    # so these calls can only succeed if no model is loaded at all
    again = quail.decode_speech(audio, model_size='no-such-model', **OPTS)
    assert again == result
    assert [type(x) for entry in again for x in entry] == \
        [type(x) for entry in result for x in entry]
    assert 'Loading Whisper model' not in capsys.readouterr().out

    again = quail.decode_speech(audio, model_size='no-such-model', save=True, **OPTS)
    assert again == result

    raw = quail.decode_speech(audio, model_size='no-such-model', return_raw=True, **OPTS)
    with open(audio + '.p', 'rb') as f:
        assert raw == pickle.load(f)
    assert 'segments' in raw and 'text' in raw

    keyed = quail.decode_speech(os.path.dirname(audio), model_size='no-such-model',
                                return_dict=True, **OPTS)
    assert keyed == {audio: result}

    # the same name does fail as soon as a file has to be decoded
    with pytest.raises(RuntimeError, match='no-such-model'):
        quail.decode_speech(audio, model_size='no-such-model', overwrite=True, **OPTS)
    with pytest.raises(RuntimeError, match='no-such-model'):
        quail.decode_speech(SAMPLE, model_size='no-such-model', **OPTS)


@needs_whisper
def test_reuse_is_much_faster_than_decoding(saved):
    audio, result = saved
    start = time.time()
    assert quail.decode_speech(audio, model_size='tiny', **OPTS) == result
    assert time.time() - start < 0.5


@needs_whisper
def test_reuse_reads_the_transcript_and_overwrite_decodes_again(saved, tmp_path):
    audio, result = saved
    work = str(tmp_path / 'sample.wav')
    shutil.copy(audio, work)

    # a transcript corrected by hand is all that is needed: the correction
    # is kept and no model is loaded
    corrected = [('PEONY',) + result[0][1:]] + result[1:]
    with open(work + '.txt', 'w') as f:
        f.write(''.join('%s,%.3f,%.3f\n' % entry for entry in corrected))
    assert quail.decode_speech(work, model_size='no-such-model', **OPTS) == corrected

    # the raw result is read from the JSON copy; without it the file is
    # decoded (so a model is needed)
    with pytest.raises(RuntimeError, match='no-such-model'):
        quail.decode_speech(work, model_size='no-such-model', return_raw=True, **OPTS)
    shutil.copy(audio + '.json', work + '.json')
    raw = quail.decode_speech(work, model_size='no-such-model', return_raw=True, **OPTS)
    assert isinstance(raw, dict) and 'segments' in raw

    # overwrite=True decodes again and, with save=True, replaces the files
    fresh = quail.decode_speech(work, model_size='tiny', save=True, overwrite=True, **OPTS)
    assert fresh == result
    assert quail.load_transcript(work + '.txt') == result


@needs_whisper
def test_saved_json_holds_the_raw_result(saved):
    """The JSON copy of the raw result gives the same words and times as the
    result that was returned when it was saved."""
    from quail.decode_speech import _parse_result
    audio, result = saved
    with open(audio + '.json') as f:
        raw = json.load(f)
    assert _parse_result(raw) == result


@needs_whisper
def test_a_transcript_in_another_format_is_not_reused(saved, tmp_path):
    """A saved transcript that is not WORD,ONSET,OFFSET (plain text, as
    older versions wrote) has no times, so the file is decoded again."""
    audio, result = saved
    work = str(tmp_path / 'sample.wav')
    shutil.copy(audio, work)
    with open(work + '.txt', 'w') as f:
        f.write('rose carnation tiger barn donkey\n')
    with pytest.raises(RuntimeError, match='no-such-model'):
        quail.decode_speech(work, model_size='no-such-model', **OPTS)
    assert quail.decode_speech(work, model_size='tiny', **OPTS) == result


class _WritesAFileWhenUnpickled(object):
    """Stands in for a hostile pickle: unpickling it creates a marker file."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, 'w'))


@needs_whisper
@pytest.mark.parametrize('return_raw', [False, True])
def test_a_pickle_next_to_the_audio_is_never_loaded(saved, tmp_path, return_raw):
    """decode_speech must not unpickle <audio>.p: a file that merely sits
    next to an audio file could otherwise run code."""
    audio, result = saved
    work = str(tmp_path / 'sample.wav')
    shutil.copy(audio, work)
    marker = str(tmp_path / 'unpickled.marker')
    with open(work + '.p', 'wb') as f:
        pickle.dump(_WritesAFileWhenUnpickled(marker), f)
    # the planted pickle really does act when loaded
    with open(work + '.p', 'rb') as f:
        pickle.load(f).close()
    assert os.path.exists(marker)
    os.remove(marker)

    # no transcript: decoded with the model, pickle ignored
    out = quail.decode_speech(work, model_size='tiny', return_raw=return_raw, **OPTS)
    assert not os.path.exists(marker)
    # with a saved transcript (and raw JSON) present: reused, pickle ignored
    shutil.copy(audio + '.txt', work + '.txt')
    shutil.copy(audio + '.json', work + '.json')
    again = quail.decode_speech(work, model_size='no-such-model', return_raw=return_raw, **OPTS)
    assert not os.path.exists(marker)
    if return_raw:
        assert 'segments' in out and 'segments' in again
    else:
        assert out == result and again == result


@needs_whisper
def test_save_with_return_raw_writes_the_same_transcript(saved, tmp_path):
    audio, result = saved
    work = str(tmp_path / 'sample.wav')
    shutil.copy(audio, work)
    raw = quail.decode_speech(work, model_size='tiny', save=True, return_raw=True, **OPTS)
    assert isinstance(raw, dict) and 'segments' in raw
    assert quail.load_transcript(work + '.txt') == result


@needs_whisper
def test_silence_saves_an_empty_transcript_that_is_reused(tmp_path):
    wav = str(tmp_path / 'silence.wav')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                    'anullsrc=r=16000:cl=mono', '-t', '2', wav], check=True)
    result = quail.decode_speech(wav, model_size='tiny', save=True, **OPTS)
    assert os.path.isfile(wav + '.txt') and os.path.isfile(wav + '.p')
    assert quail.load_transcript(wav + '.txt') == result
    assert quail.decode_speech(wav, model_size='no-such-model', **OPTS) == result


@needs_whisper
@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')
def test_audio_longer_than_a_minute_saves_a_full_transcript(saved, tmp_path):
    """Issue #117: with save=True, a recording longer than a minute gave a
    blank transcript file."""
    audio, single = saved
    long_wav = str(tmp_path / 'long.wav')
    listing = tmp_path / 'parts.txt'
    listing.write_text("file '%s'\nfile '%s'\n" % (SAMPLE, SAMPLE))
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0',
                    '-i', str(listing), '-c', 'copy', long_wav], check=True)
    duration = float(subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
         'default=noprint_wrappers=1:nokey=1', long_wav],
        check=True, capture_output=True, text=True).stdout)
    assert duration > 120

    result = quail.decode_speech(long_wav, model_size='tiny', save=True, **OPTS)
    with open(long_wav + '.txt') as f:
        lines = f.read().splitlines()
    assert len(lines) == len(result) > len(single)
    assert all(LINE.match(line) for line in lines)
    assert quail.load_transcript(long_wav + '.txt') == result
    assert os.path.getsize(long_wav + '.p') > 0
    # words are found in both halves of the recording, well past one minute
    onsets = [onset for word, onset, offset in result]
    assert min(onsets) < 30 and max(onsets) > 90
    assert all(offset <= duration for word, onset, offset in result)
    words = [word for word, onset, offset in result]
    assert words.count('TIGER') >= 2


@needs_whisper
def test_egg_with_recall_times_from_decoded_lists(saved, tmp_path):
    """The recipe of the load_transcript docstring, on two real recordings"""
    audio, _ = saved
    files = []
    for name, (start, stop) in [('list0.wav', (0, 20)), ('list1.wav', (36, 46))]:
        files.append(str(tmp_path / name))
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', SAMPLE, '-ss',
                        str(start), '-to', str(stop), '-f', 'wav', files[-1]], check=True)
    lists = [quail.decode_speech(f, model_size='tiny', save=True, **OPTS) for f in files]
    assert lists == [quail.load_transcript(f + '.txt') for f in files]
    assert all(len(lst) >= 2 for lst in lists)

    pres = [['ROSE', 'CARNATION', 'TIGER', 'LILY'], ['BARN', 'DONKEY', 'HORSE', 'COW']]
    egg = quail.Egg(pres=[pres],
                    rec=[[[word for word, onset, offset in lst] for lst in lists]],
                    rec_onsets=[[[onset for word, onset, offset in lst] for lst in lists]],
                    rec_offsets=[[[offset for word, onset, offset in lst] for lst in lists]])
    for i, lst in enumerate(lists):
        n = len(lst)
        assert egg.get_rec_items().iloc[i].tolist()[:n] == [w for w, on, off in lst]
        assert egg.rec_onsets.iloc[i].tolist()[:n] == [on for w, on, off in lst]
        assert egg.rec_offsets.iloc[i].tolist()[:n] == [off for w, on, off in lst]

    irt = egg.analyze('irt').data
    gap = egg.analyze('irt', irt_from='offset').data
    for i, lst in enumerate(lists):
        n = len(lst) - 1
        expected = [lst[k + 1][1] - lst[k][1] for k in range(n)]
        silent = [lst[k + 1][1] - lst[k][2] for k in range(n)]
        np.testing.assert_allclose(irt.iloc[i].values[:n], expected, atol=1e-9)
        np.testing.assert_allclose(gap.iloc[i].values[:n], silent, atol=1e-9)
        assert all(s >= 0 for s in silent) and all(e > 0 for e in expected)
    crl = egg.analyze('lagcrl').data
    assert crl.shape == (2, 9)
