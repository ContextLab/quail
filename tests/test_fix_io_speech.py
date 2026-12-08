"""Tests for decode_speech on real audio with the real Whisper 'tiny' model."""
import importlib
import os
import shutil
import string
import subprocess

import pytest

import quail
ds_module = importlib.import_module("quail.decode_speech")

whisper = pytest.importorskip('whisper')

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'data', 'sample.wav')
SAMPLE_DURATION = 61.86  # seconds (ffprobe)
# words that are spoken in data/sample.wav and that the tiny model gets right
SPOKEN = ['ROSE', 'CARNATION', 'TIGER', 'BARN', 'DONKEY']

pytestmark = pytest.mark.skipif(not os.path.exists(SAMPLE),
                                reason='data/sample.wav is not available')


def _check_transcript(result):
    assert isinstance(result, list) and len(result) >= 8
    words = [w for w, start, end in result]
    for spoken in SPOKEN:
        assert spoken in words
    assert words.index('ROSE') < words.index('CARNATION') < words.index('TIGER') \
        < words.index('BARN') < words.index('DONKEY')
    for w in words:
        assert w == w.upper() and w == w.strip() and w != ''
        assert w[0] not in string.punctuation and w[-1] not in string.punctuation
    onsets = [float(start) for w, start, end in result]
    offsets = [float(end) for w, start, end in result]
    assert all(0 <= on < off <= SAMPLE_DURATION for on, off in zip(onsets, offsets))
    assert onsets == sorted(onsets) and len(set(onsets)) == len(onsets)
    assert offsets == sorted(offsets) and len(set(offsets)) == len(offsets)
    # each word starts no earlier than the previous one ends
    assert all(on >= prev for on, prev in zip(onsets[1:], offsets[:-1]))


@pytest.fixture(scope='module')
def sample_result():
    return quail.decode_speech(SAMPLE, model_size='tiny', fp16=False, temperature=0)


def test_sample_transcript(sample_result):
    _check_transcript(sample_result)


def test_upper_case_extension(tmp_path, sample_result):
    upper = str(tmp_path / 'SAMPLE.WAV')
    shutil.copy(SAMPLE, upper)
    result = quail.decode_speech(upper, model_size='tiny', fp16=False, temperature=0)
    _check_transcript(result)
    assert [w for w, s, e in result] == [w for w, s, e in sample_result]


@pytest.fixture(scope='module')
def clips(tmp_path_factory):
    """Three different pieces of the sample recording, with names whose
    sorted order differs from the order they are created in."""
    folder = tmp_path_factory.mktemp('clips')
    pieces = {'c_flowers.wav': (0, 10), 'a_barn.WAV': (36, 46), 'b_tiger.wav': (11, 20)}
    for name, (start, stop) in pieces.items():
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', SAMPLE,
                        '-ss', str(start), '-to', str(stop), '-f', 'wav',
                        str(folder / name)], check=True)
    (folder / 'notes.txt').write_text('not audio\n')
    return folder


def test_directory_results_are_in_sorted_filename_order(clips):
    results = quail.decode_speech(str(clips), model_size='tiny', fp16=False, temperature=0)
    assert isinstance(results, list) and len(results) == 3
    words = [[w for w, s, e in r] for r in results]
    assert 'BARN' in words[0]
    assert 'TIGER' in words[1]
    assert 'ROSE' in words[2] and 'CARNATION' in words[2]
    assert 'TIGER' not in words[0] and 'ROSE' not in words[1]


def test_directory_results_can_be_keyed_by_file(clips):
    results = quail.decode_speech(str(clips), model_size='tiny', fp16=False, temperature=0,
                                  return_dict=True)
    assert list(results) == [str(clips / 'a_barn.WAV'), str(clips / 'b_tiger.wav'),
                             str(clips / 'c_flowers.wav')]
    assert 'BARN' in [w for w, s, e in results[str(clips / 'a_barn.WAV')]]
    assert 'TIGER' in [w for w, s, e in results[str(clips / 'b_tiger.wav')]]
    assert 'CARNATION' in [w for w, s, e in results[str(clips / 'c_flowers.wav')]]
    for r in results.values():
        assert all(0 <= s < e <= 10.5 for w, s, e in r)


def test_undecodable_file_raises(tmp_path):
    bad = tmp_path / 'broken.wav'
    bad.write_text('this is not audio')
    with pytest.raises(RuntimeError, match='broken.wav'):
        quail.decode_speech(str(bad), model_size='tiny', fp16=False, temperature=0)


def test_undecodable_file_in_directory_raises(tmp_path):
    shutil.copy(SAMPLE, str(tmp_path / 'good.wav'))
    (tmp_path / 'bad.wav').write_text('this is not audio')
    with pytest.raises(RuntimeError, match='bad.wav'):
        quail.decode_speech(str(tmp_path), model_size='tiny', fp16=False, temperature=0)


def test_missing_and_unsupported_paths_raise(tmp_path):
    with pytest.raises(FileNotFoundError, match='absent.wav'):
        quail.decode_speech(str(tmp_path / 'absent.wav'), model_size='tiny')
    other = tmp_path / 'notes.txt'
    other.write_text('hello')
    with pytest.raises(ValueError, match='audio file'):
        quail.decode_speech(str(other), model_size='tiny')


def test_punctuation_is_stripped_from_words():
    clean = ds_module._clean_word
    assert clean(' apple,') == 'APPLE'
    assert clean('Dog.') == 'DOG'
    assert clean('"tiger!"') == 'TIGER'
    assert clean("don't") == "DON'T"
    assert clean('ice-cream?') == 'ICE-CREAM'
    assert clean(' ... ') == ''


@pytest.mark.skipif(shutil.which('say') is None or shutil.which('ffmpeg') is None,
                    reason="needs the macOS 'say' command and ffmpeg")
def test_punctuation_is_stripped_from_real_transcript(tmp_path):
    """Whisper punctuates sentences; the words returned must not carry it."""
    aiff = str(tmp_path / 'sentence.aiff')
    wav = str(tmp_path / 'sentence.wav')
    subprocess.run(['say', '-o', aiff,
                    'I bought an apple, a banana, and a tiger. Then I went home.'],
                   check=True)
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', aiff, '-ar',
                    '16000', '-ac', '1', wav], check=True)

    raw = quail.decode_speech(wav, model_size='tiny', fp16=False, temperature=0, return_raw=True)
    raw_words = [w['word'].strip() for seg in raw['segments'] for w in seg['words']]
    # the check below only means something if Whisper did punctuate
    assert any(w[-1] in ',.' for w in raw_words), raw_words

    result = quail.decode_speech(wav, model_size='tiny', fp16=False, temperature=0)
    words = [w for w, s, e in result]
    assert len(words) == len(raw_words)
    for w in words:
        assert w[-1] not in string.punctuation and w[0] not in string.punctuation
    for spoken in ['APPLE', 'BANANA', 'TIGER', 'HOME']:
        assert spoken in words


def test_returns_docstring_describes_the_tuples():
    doc = quail.decode_speech.__doc__
    returns = doc.split('Returns')[1]
    assert 'list of str' not in returns
    assert 'tuple' in returns and 'sorted' in returns
