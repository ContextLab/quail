"""
Builds quail/data/naturalistic.egg from the data of the Sherlock paper

Source: Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). Geometric
models reveal behavioural and neural signatures of transforming naturalistic
experiences into episodic memories. Nature Human Behaviour, 5, 905-919.
https://doi.org/10.1038/s41562-021-01051-6

Data: https://github.com/ContextLab/sherlock-topic-model-paper at commit
81f90b8afa6dd714b780208bd89d1f1a26159ff5, files data/processed/video_events.npy
(the 30 events of the video, as topic vectors) and
data/processed/recall_events.npy (for each of the 17 participants, the events
of their recall, as topic vectors). Get them with

    git clone https://github.com/ContextLab/sherlock-topic-model-paper
    git -C sherlock-topic-model-paper show 81f90b8:data/processed/video_events.npy > video_events.npy
    git -C sherlock-topic-model-paper show 81f90b8:data/processed/recall_events.npy > recall_events.npy

The script checks the SHA-256 of both files. recall_events.npy holds a pickled
object array: it is unpickled with quail's restricted unpickler (numbers,
strings and numpy arrays only; see quail/legacy.py), never with np.load.

The egg is built as in the paper's code (code/notebooks/main/
list-learning_analysis.ipynb): one list per participant; the presented items
are the video events, with 'item' = the event's index and 'topics' = its topic
vector; the recalled items are the participant's recall events, with
'topics' = the recall event's topic vector and 'item' = the index of the video
event it matches, `np.argmax(1 - cdist(video_events, recall_events,
'correlation'), 0)`. 'temporal' is the event index for presented events and
the index of the matched video event for recalled events. The distance
function of 'topics' is 'correlation' (the paper's), so that
`egg.analyze('spc', match='best', features=['topics'])` reproduces the paper's
call, which passed distance='correlation'.

Usage: python scripts/make_naturalistic_egg.py <folder with the two .npy files> [output]
(output defaults to quail/data/naturalistic.egg)
"""
import ast
import hashlib
import io
import os
import sys

import numpy as np
from scipy.spatial.distance import cdist

import quail
from quail.legacy import _DataUnpickler

COMMIT = '81f90b8afa6dd714b780208bd89d1f1a26159ff5'
REPOSITORY = 'https://github.com/ContextLab/sherlock-topic-model-paper'
SHA256 = {
    'video_events.npy': 'f9df8eaa667e98d4dd078fda04cabe55ac52d62c18f3c4e9da61ffd7709069f9',
    'recall_events.npy': 'a1a1210f9b764debc06586919c675dfbe68bc2be55cf32fe4c6c21495531b16c',
}
REFERENCE = ('Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). '
             'Geometric models reveal behavioural and neural signatures of '
             'transforming naturalistic experiences into episodic memories. '
             'Nature Human Behaviour, '
             '5, 905-919. https://doi.org/10.1038/s41562-021-01051-6')


def read_npy(path):
    """Reads a .npy file; an object array is unpickled with the restricted unpickler"""
    with open(path, 'rb') as f:
        raw = f.read()
    digest = hashlib.sha256(raw).hexdigest()
    name = os.path.basename(path)
    if digest != SHA256[name]:
        raise ValueError('%s has SHA-256 %s, expected %s (the file at commit %s)'
                         % (path, digest, SHA256[name], COMMIT))
    buf = io.BytesIO(raw)
    major, minor = np.lib.format.read_magic(buf)
    header_len_size = 2 if major == 1 else 4
    header_len = int.from_bytes(buf.read(header_len_size), 'little')
    header = ast.literal_eval(buf.read(header_len).decode('latin1'))
    dtype = np.dtype(header['descr'])
    if dtype.hasobject:
        value = _DataUnpickler(buf).load()
    else:
        value = np.frombuffer(buf.read(), dtype=dtype).reshape(header['shape'])
    return np.asarray(value), digest


def build(folder):
    video, _ = read_npy(os.path.join(folder, 'video_events.npy'))
    recalls, _ = read_npy(os.path.join(folder, 'recall_events.npy'))
    video = np.asarray(video, dtype=float)
    assert video.shape == (30, 100), video.shape
    assert len(recalls) == 17, len(recalls)

    pres, rec = [], []
    for r in recalls:
        r = np.asarray(r, dtype=float)
        matched = np.argmax(1 - cdist(video, r, 'correlation'), 0)
        pres.append([[{'item': i, 'topics': np.array(v), 'temporal': i}
                      for i, v in enumerate(video)]])
        rec.append([[{'item': int(m), 'topics': np.array(t), 'temporal': int(m)}
                     for m, t in zip(matched, r)]])

    meta = {
        'description': 'Topic vectors of the 30 events of the first episode '
                       'of BBC Sherlock (presented items) and of the events '
                       "of each of 17 participants' spoken recalls of it "
                       '(recalled items). Recalled items: item and temporal '
                       'are the index of the video event each recall event '
                       "matches best (largest correlation), the paper's rule.",
        'reference': REFERENCE,
        'doi': '10.1038/s41562-021-01051-6',
        'source': REPOSITORY + ' (commit ' + COMMIT + '), '
                  'data/processed/video_events.npy and recall_events.npy',
        'sha256': dict(SHA256),
    }
    return quail.Egg(pres=pres, rec=rec,
                     dist_funcs={'topics': 'correlation', 'temporal': 'euclidean'},
                     meta=meta)


if __name__ == '__main__':
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'quail', 'data',
        'naturalistic.egg')
    egg = build(sys.argv[1])
    egg.save(out)
    print('wrote', out, egg.n_subjects, 'subjects,', egg.n_lists, 'list(s),',
          egg.list_length, 'presented events')
