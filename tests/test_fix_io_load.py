"""Tests for loading and saving eggs, transcripts and psiTurk databases.

Everything here uses real files written under tmp_path, the datasets bundled
with quail, and a real SQLite database.
"""
import json
import os
import pickle
import sqlite3
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import quail
from quail import load as quail_load_module
from quail.load import load_fegg, load_egg, _load_recall_data, _db2df

BUNDLED = ['automatic', 'manual', 'naturalistic', 'cmr', 'murd62', 'frfr']


@pytest.fixture(scope='module')
def small_egg():
    return quail.load_example_data('automatic').crack(subjects=[0, 1],
                                                      lists=[0, 1, 2])


def _same_egg(a, b):
    assert a.n_subjects == b.n_subjects
    assert a.n_lists == b.n_lists
    assert a.list_length == b.list_length
    assert a.get_pres_items().values.tolist() == b.get_pres_items().values.tolist()
    ra = a.get_rec_items().astype(object).where(a.get_rec_items().notnull(), None)
    rb = b.get_rec_items().astype(object).where(b.get_rec_items().notnull(), None)
    assert ra.values.tolist() == rb.values.tolist()
    assert a.pres.values.tolist() == b.pres.values.tolist()
    assert a.dist_funcs == b.dist_funcs


# item 6 ---------------------------------------------------------------------

@pytest.mark.parametrize('name', BUNDLED)
def test_load_returns_every_bundled_dataset(name):
    egg = quail.load(name)
    assert isinstance(egg, quail.Egg)
    reference = quail.load_example_data(name)
    assert egg.n_subjects == reference.n_subjects > 0
    assert egg.n_lists == reference.n_lists > 0
    assert egg.list_length == reference.list_length > 0
    pd.testing.assert_frame_equal(egg.get_pres_items(),
                                  reference.get_pres_items())
    pd.testing.assert_frame_equal(egg.get_rec_items(),
                                  reference.get_rec_items())


def test_load_example_alias():
    assert quail.load('example').n_subjects == quail.load('automatic').n_subjects


def test_load_docstring_lists_bundled_datasets():
    for name in BUNDLED:
        assert "'" + name + "'" in quail.load.__doc__


def test_load_unknown_name_raises(tmp_path):
    with pytest.raises(ValueError, match='no_such_thing'):
        quail.load(str(tmp_path / 'no_such_thing'))


# item 7 ---------------------------------------------------------------------

@pytest.mark.parametrize('analysis', ['accuracy', 'spc', 'lagcrp', 'fingerprint'])
def test_fried_egg_round_trip(tmp_path, small_egg, analysis):
    fegg = small_egg.analyze(analysis)
    path = str(tmp_path / 'result.fegg')
    fegg.save(path)
    for loader in (load_fegg, quail.load):
        loaded = loader(path)
        assert isinstance(loaded, quail.FriedEgg)
        pd.testing.assert_frame_equal(loaded.data, fegg.data)
        assert loaded.analysis == fegg.analysis == analysis
        assert loaded.list_length == fegg.list_length
        assert loaded.n_lists == fegg.n_lists
        assert loaded.n_subjects == fegg.n_subjects
        assert loaded.position == fegg.position
        assert loaded.date_created == fegg.date_created


def test_fried_egg_round_trip_without_extension(tmp_path, small_egg):
    fegg = small_egg.analyze('pfr')
    stem = str(tmp_path / 'myresult')
    fegg.save(stem)
    assert os.path.exists(stem + '.fegg')
    for loaded in (quail.load(stem), load_fegg(stem), load_fegg(stem + '.fegg')):
        pd.testing.assert_frame_equal(loaded.data, fegg.data)
        assert loaded.analysis == 'pfr'


def test_load_fegg_rejects_an_egg(tmp_path, small_egg):
    path = str(tmp_path / 'an_egg.egg')
    small_egg.save(path)
    with pytest.raises(ValueError, match='fried egg'):
        load_fegg(path)


# item 8 ---------------------------------------------------------------------

@pytest.mark.parametrize('update', [True, False])
def test_egg_round_trip(tmp_path, small_egg, update):
    path = str(tmp_path / 'data.egg')
    small_egg.save(path)
    for loaded in (load_egg(path, update=update), quail.load(path, update=update)):
        assert isinstance(loaded, quail.Egg)
        _same_egg(loaded, small_egg)


def test_egg_round_trip_without_extension(tmp_path, small_egg):
    stem = str(tmp_path / 'myegg')
    small_egg.save(stem)
    assert os.path.exists(stem + '.egg')
    assert not os.path.exists(stem)
    _same_egg(quail.load(stem), small_egg)
    _same_egg(quail.load_egg(stem), small_egg)
    _same_egg(quail.load_egg(stem + '.egg'), small_egg)


def test_egg_round_trip_keeps_meta(tmp_path):
    egg = quail.Egg(pres=[[['cat', 'dog', 'bat']]], rec=[[['bat', 'cat']]],
                    meta={'experiment': 'pets', 'ids': ['s1']})
    path = str(tmp_path / 'meta.egg')
    egg.save(path)
    for update in (True, False):
        loaded = load_egg(path, update=update)
        assert loaded.meta == {'experiment': 'pets', 'ids': ['s1']}
        assert loaded.get_pres_items().values.tolist() == [['cat', 'dog', 'bat']]
        assert loaded.get_rec_items().iloc[0].tolist()[:2] == ['bat', 'cat']


def test_load_egg_rejects_non_egg_files(tmp_path, small_egg):
    text = tmp_path / 'notes.egg'
    text.write_text('this is not an egg\n')
    with pytest.raises(ValueError, match='not a quail egg'):
        load_egg(str(text))
    with pytest.raises(ValueError, match='not a quail egg'):
        quail.load(str(text))

    other = tmp_path / 'list.egg'
    with open(other, 'wb') as f:
        pickle.dump([1, 2, 3], f)
    with pytest.raises(ValueError, match='not a quail egg'):
        load_egg(str(other))

    fegg = str(tmp_path / 'res.fegg')
    small_egg.analyze('accuracy').save(fegg)
    with pytest.raises(ValueError, match='not a quail egg'):
        load_egg(fegg)


def test_load_egg_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_egg(str(tmp_path / 'nothing_here.egg'))


def test_load_egg_reads_pickled_egg_object(tmp_path, small_egg):
    """Eggs pickled whole (the pre-joblib format) still load."""
    path = str(tmp_path / 'old.egg')
    with open(path, 'wb') as f:
        pickle.dump(small_egg, f)
    _same_egg(load_egg(path), small_egg)


# item 10 --------------------------------------------------------------------

def test_import_quail_with_warnings_as_errors():
    proc = subprocess.run([sys.executable, '-W', 'error', '-c', 'import quail'],
                          capture_output=True, text=True,
                          env=dict(os.environ, MPLBACKEND='Agg'))
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize('module', ['load', 'egg', 'plot', 'fingerprint',
                                    'decode_speech'])
def test_source_compiles_without_warnings(module):
    path = os.path.join(os.path.dirname(quail.__file__), module + '.py')
    with open(path) as f:
        source = f.read()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compile(source, path, 'exec')


# item 11 --------------------------------------------------------------------

WORDS = [['CARNATION', 'TULIP', 'ICE CREAM'], ['DOG'], [], ['OAK', 'ELM']]


def _write_transcripts(folder, subid, style, nested=True):
    base = os.path.join(folder, subid) if nested else folder
    os.makedirs(base, exist_ok=True)
    for i, words in enumerate(WORDS):
        path = os.path.join(base, subid + '-' + str(i) + '.wav.txt')
        with open(path, 'w') as f:
            for w in words:
                if style == 'quoted':
                    f.write('"' + w + '"\n')
                elif style == 'single_quoted':
                    f.write("'" + w + "'\n")
                elif style == 'padded':
                    f.write('  ' + w + ' \n')
                else:
                    f.write(w + '\n')


@pytest.mark.parametrize('style', ['plain', 'quoted', 'single_quoted', 'padded'])
@pytest.mark.parametrize('nested', [True, False])
def test_transcripts_quoted_and_unquoted_read_the_same(tmp_path, style, nested):
    folder = str(tmp_path / style) + os.sep
    _write_transcripts(folder, 'sub1', style, nested=nested)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        recalled = _load_recall_data(folder, 'sub1', n_lists=len(WORDS))
    assert recalled == WORDS


def test_transcript_words_on_one_line(tmp_path):
    folder = str(tmp_path) + os.sep
    with open(folder + 'sub2-0.wav.txt', 'w') as f:
        f.write('"CARNATION", "TULIP" ,ROSE\n')
    with open(folder + 'sub2-1.wav.txt', 'w') as f:
        f.write('CARNATION,TULIP,ROSE\n')
    recalled = _load_recall_data(folder, 'sub2', n_lists=2)
    assert recalled == [['CARNATION', 'TULIP', 'ROSE']] * 2


def test_missing_transcript_gives_empty_list_and_warning(tmp_path):
    folder = str(tmp_path) + os.sep
    for i, words in [(0, ['APPLE', 'PEAR']), (2, ['PLUM'])]:
        with open(folder + 'sub3-' + str(i) + '.wav.txt', 'w') as f:
            f.write('\n'.join(words) + '\n')
    with pytest.warns(UserWarning, match=r'sub3-1\.wav\.txt'):
        recalled = _load_recall_data(folder, 'sub3', n_lists=3)
    # the missing list is empty: it does not repeat list 0 and does not shift
    # list 2 into its place
    assert recalled == [['APPLE', 'PEAR'], [], ['PLUM']]


def test_transcript_files_are_closed(tmp_path):
    folder = str(tmp_path) + os.sep
    _write_transcripts(folder, 'sub4', 'quoted')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ResourceWarning)
        _load_recall_data(folder, 'sub4', n_lists=len(WORDS))
        import gc
        gc.collect()
    # the files can be removed and the folder emptied straight away
    for i in range(len(WORDS)):
        os.remove(os.path.join(folder, 'sub4', 'sub4-' + str(i) + '.wav.txt'))
    assert os.listdir(os.path.join(folder, 'sub4')) == []


# item 12 --------------------------------------------------------------------

PSITURK_COLUMNS = """
    uniqueid VARCHAR(128) NOT NULL PRIMARY KEY,
    assignmentid VARCHAR(128) NOT NULL,
    workerid VARCHAR(128) NOT NULL,
    hitid VARCHAR(128) NOT NULL,
    ipaddress VARCHAR(128),
    browser VARCHAR(128),
    platform VARCHAR(128),
    language VARCHAR(128),
    cond INTEGER,
    counterbalance INTEGER,
    codeversion VARCHAR(128),
    beginhit DATETIME,
    beginexp DATETIME,
    endhit DATETIME,
    bonus FLOAT,
    status INTEGER,
    mode VARCHAR(128),
    datastring TEXT
"""

N_LISTS = 16
LIST_LENGTH = 16
CATEGORIES = ['FRUIT', 'TOOLS', 'BIRDS', 'FABRIC']
SIZES = ['small', 'large']


def _wordpool():
    words = ['W' + chr(65 + i // 26) + chr(65 + i % 26) + 'X' * (i % 4)
             for i in range(N_LISTS * LIST_LENGTH)]
    return pd.DataFrame({'WORD': words,
                         'CATEGORY': [CATEGORIES[i % 4] for i in range(len(words))],
                         'SIZE': [SIZES[i % 2] for i in range(len(words))]})


def _stimulus_html(word, k):
    # the layout loadEL's regular expressions parse: '>WORD<', 'rgb(r,g,b)',
    # 'top:N%;' and 'left:N%'
    return ('<p style="color:rgb(' + str(k) + ',' + str(2 * k) + ',' +
            str(3 * k) + ');position:absolute;top:' + str(10 + k) + '%;left:' +
            str(20 + k) + '%">' + word + '</p>')


def _participant(uniqueid, experimenter, words, offset):
    """Trial records in the form psiTurk stores them in `datastring`."""
    records = [{'uniqueid': uniqueid, 'current_trial': 0, 'dateTime': 1,
                'trialdata': {'responses': json.dumps({'Q1': experimenter}),
                              'trial_type': 'survey-text', '0': 'numeric key'}}]
    order = np.roll(np.arange(len(words)), offset)
    trial = 1
    for lst in range(N_LISTS):
        for pos in range(LIST_LENGTH):
            k = lst * LIST_LENGTH + pos
            records.append({'uniqueid': uniqueid, 'current_trial': trial,
                            'dateTime': 1 + trial,
                            'trialdata': {'stimulus': _stimulus_html(words[order[k]], pos),
                                          'listNumber': lst,
                                          'trial_type': 'single-stim',
                                          'rt': 2000}})
            trial += 1
    # psiTurk also stores (key, value) pairs as two-item lists
    records.append({'uniqueid': uniqueid, 'current_trial': trial,
                    'dateTime': 1 + trial, 'trialdata': ['phase', 'done']})
    presented = [[words[order[lst * LIST_LENGTH + pos]] for pos in range(LIST_LENGTH)]
                 for lst in range(N_LISTS)]
    return records, presented


@pytest.fixture(scope='module')
def psiturk(tmp_path_factory):
    """A real SQLite database, wordpool file and transcript folder."""
    # sqlalchemy comes with the optional "efficient-learning" extra
    pytest.importorskip('sqlalchemy')
    root =tmp_path_factory.mktemp('psiturk')
    wordpool = _wordpool()
    wordpool_path = str(root / 'wordpool.csv')
    wordpool.to_csv(wordpool_path, index=False)
    words = wordpool['WORD'].tolist()

    subjects = {
        'debugA1:debugB1': ('Kirsten', '1.0', 0),
        'debugA2:debugB2': ('paxton', '2.0', 5),
        'debugA3:debugB3': ('a stranger', '1.0', 9),   # not an experimenter
        'debugA4:debugB4': ('Lucy', '9.9', 3),         # another experiment
    }
    presented, recalled = {}, {}
    db_path = str(root / 'participants.db')
    conn = sqlite3.connect(db_path)
    conn.execute('CREATE TABLE turkdemo (' + PSITURK_COLUMNS + ')')
    recpath = str(root / 'audio') + os.sep
    for uid, (experimenter, version, offset) in subjects.items():
        records, pres = _participant(uid, experimenter, words, offset)
        presented[uid] = pres
        conn.execute('INSERT INTO turkdemo (uniqueid, assignmentid, workerid, '
                     'hitid, codeversion, status, mode, datastring) '
                     'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                     (uid, uid.split(':')[1], uid.split(':')[0], 'hit',
                      version, 4, 'debug',
                      json.dumps({'data': records, 'condition': 0})))
        # recalls: every other word of each list, backwards, plus an intrusion
        recalled[uid] = [list(reversed(lst[::2])) + ['INTRUSION'] for lst in pres]
        os.makedirs(os.path.join(recpath, uid))
        for i, rec in enumerate(recalled[uid]):
            with open(os.path.join(recpath, uid, uid + '-' + str(i) + '.wav.txt'), 'w') as f:
                f.write(''.join('"' + w + '"\n' for w in rec))
    # a participant who never started: no datastring
    conn.execute('INSERT INTO turkdemo (uniqueid, assignmentid, workerid, hitid, '
                 'codeversion) VALUES (?, ?, ?, ?, ?)',
                 ('debugA5:debugB5', 'debugB5', 'debugA5', 'hit', '1.0'))
    conn.commit()
    conn.close()
    return {'db': db_path, 'wordpool': wordpool_path, 'recpath': recpath,
            'presented': presented, 'recalled': recalled,
            'wordpool_df': wordpool}


def test_db2df_reads_real_sqlite_database(psiturk):
    df = _db2df(psiturk['db'])
    per_subject = 1 + N_LISTS * LIST_LENGTH + 1
    assert len(df) == 4 * per_subject
    assert sorted(df['uniqueid'].unique()) == ['debugA1:debugB1', 'debugA2:debugB2',
                                               'debugA3:debugB3', 'debugA4:debugB4']
    # codeversion of each participant's row is attached to their trials
    versions = df.groupby('uniqueid')['exp_version'].unique().apply(list).to_dict()
    assert versions == {'debugA1:debugB1': ['1.0'], 'debugA2:debugB2': ['2.0'],
                        'debugA3:debugB3': ['1.0'], 'debugA4:debugB4': ['9.9']}
    # fields with numeric names are dropped, two-item lists become a field
    assert '0' not in df.columns
    assert (df['phase'] == 'done').sum() == 4
    stim = df[(df['uniqueid'] == 'debugA2:debugB2') & (df['trial_type'] == 'single-stim')]
    assert len(stim) == N_LISTS * LIST_LENGTH
    first = psiturk['presented']['debugA2:debugB2'][0][0]
    assert stim['stimulus'].iloc[0] == _stimulus_html(first, 0)
    assert stim['listNumber'].tolist() == [l for l in range(N_LISTS) for _ in range(LIST_LENGTH)]


def test_db2df_applies_filters(psiturk):
    only = lambda d: d[d['uniqueid'] == 'debugA1:debugB1']
    df = _db2df(psiturk['db'], filter_func=[only])
    assert set(df['uniqueid']) == {'debugA1:debugB1'}
    assert len(df) == 1 + N_LISTS * LIST_LENGTH + 1


def test_db2df_missing_database_raises(tmp_path):
    pytest.importorskip('sqlalchemy')
    with pytest.raises(Exception) as err:
        _db2df(str(tmp_path / 'absent.db'))
    assert 'turkdemo' in str(err.value) or 'absent.db' in str(err.value)
    # looking for a database must not create one
    assert not os.path.exists(str(tmp_path / 'absent.db'))


def test_loadEL_end_to_end(psiturk):
    egg = quail.loadEL(dbpath=psiturk['db'], recpath=psiturk['recpath'],
                       wordpool=psiturk['wordpool'], experiments=['1.0', '2.0'])
    kept = ['debugA1:debugB1', 'debugA2:debugB2']
    assert isinstance(egg, quail.Egg)
    assert egg.meta == {'ids': kept}
    assert (egg.n_subjects, egg.n_lists, egg.list_length) == (2, N_LISTS, LIST_LENGTH)

    pool = psiturk['wordpool_df'].set_index('WORD')
    pres_items = egg.get_pres_items()
    rec_items = egg.get_rec_items()
    for s, uid in enumerate(kept):
        for lst in range(N_LISTS):
            expected = psiturk['presented'][uid][lst]
            assert pres_items.loc[(s, lst)].tolist() == expected
            rec = [r for r in rec_items.loc[(s, lst)].tolist() if isinstance(r, str)]
            assert rec == psiturk['recalled'][uid][lst]

    # features parsed from the stimulus html and looked up in the wordpool
    cell = egg.pres.loc[(1, 3)].iloc[4]
    word = psiturk['presented'][kept[1]][3][4]
    assert cell['item'] == word
    assert cell['color'] == [4, 8, 12]
    assert cell['location'] == [14.0, 24.0]
    assert cell['category'] == pool.loc[word, 'CATEGORY']
    assert cell['size'] == pool.loc[word, 'SIZE']
    assert cell['wordLength'] == len(word)
    assert cell['firstLetter'] == word[0]

    # recalled words carry the features of the matching presented word, so
    # quoted transcripts match (issue #70): accuracy is 8 of 16 on every list
    rec_cell = egg.rec.loc[(0, 2)].iloc[0]
    assert rec_cell['item'] == psiturk['recalled'][kept[0]][2][0]
    assert rec_cell['category'] == pool.loc[rec_cell['item'], 'CATEGORY']
    acc = egg.analyze('accuracy').data.values
    np.testing.assert_allclose(acc, 0.5)


def test_loadEL_groupby_returns_one_egg_per_group(psiturk):
    eggs = quail.loadEL(dbpath=[psiturk['db']], recpath=psiturk['recpath'],
                        wordpool=psiturk['wordpool'], experiments=['1.0', '2.0'],
                        groupby={'exp_version': ['1.0', ['2.0']]})
    assert [e.meta for e in eggs] == [{'ids': ['debugA1:debugB1']},
                                      {'ids': ['debugA2:debugB2']}]
    assert [e.n_subjects for e in eggs] == [1, 1]
    assert (eggs[1].get_pres_items().loc[(0, 0)].tolist()
            == psiturk['presented']['debugA2:debugB2'][0])


# item 13 --------------------------------------------------------------------

def test_info_says_stimuli(capsys, small_egg):
    small_egg.info()
    out = capsys.readouterr().out
    assert 'Number of stimuli per list: 16' in out
    assert 'words' not in out
    assert 'Number of subjects: 2' in out
    assert 'Number of lists per subject: 3' in out


def test_egg_docstrings_name_the_item_key():
    assert "'stimulus' key" not in quail.Egg.__doc__
    assert "'item' key" in quail.Egg.__doc__
    crack_doc = quail.Egg.crack.__doc__
    assert 'stacked together' not in crack_doc
    assert 'subset' in crack_doc.split('Returns')[1]
