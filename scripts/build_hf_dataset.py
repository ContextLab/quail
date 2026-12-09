"""Assembles a local copy of the Hugging Face dataset repository ``contextlab/data``.

    python scripts/build_hf_dataset.py --penn <eggs dir> --sources scripts/penn/sources.json
        --out <dir> [--only NAME ...] [--write-manifest] [--allow-dirty]
    python scripts/build_hf_dataset.py --verify <dir> [<manifest>]
    python scripts/build_hf_dataset.py --set-revision <commit hash of the upload>

<eggs dir> is the output folder of ``scripts/penn/convert_all.py`` (``<name>.egg``,
``eggs.json`` and ``provenance.json``).  <sources.json> (``scripts/penn/sources.json``) holds the bibliographic data of every citation key, taken
from cdl.bib and checked against Crossref (fields ``apa``, ``doi``, ``crossref_ok``).
The output folder is laid out as the repository:

    README.md            dataset card
    index.md, index.json one entry per dataset
    behavioral/<name>.egg
    eeg/                 (not created: there are no EEG datasets yet)

With --write-manifest it also writes quail/data/datasets_index.json, the manifest shipped
with quail (name -> file, sha256, size, DOI, citation, description): quail.datasets loads
only files that match it.  --verify compares the files of a built folder with that manifest
(or another one: the manifest of a build is committed after the commit the build ran at, so
at that commit give the manifest of a later quail, e.g. the released one).

The build is reproducible: the output depends only on the eggs, the sources file and the
quail commit (no build time is written; "built" is the date of the commit).  The script
refuses to run when the quail tree has uncommitted changes that affect the output, when the
eggs were converted at another commit or with uncommitted changes, or when the sources file
is not a committed file of the tree, unless --allow-dirty is given: index.json then says
"reproducible": false, the card says so, and the folder must not be uploaded.  index.json,
index.md and the card record the quail commit, the Python and package versions, the archive
of each dataset (Wayback URL, timestamp, sha256) and the commands; see
scripts/penn/REPRODUCE.md.

Nothing is uploaded.  Every egg is loaded with ``quail.load_egg`` and its sha256 is
recorded in the index.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
QUAIL_ROOT = os.path.dirname(HERE)
sys.path.insert(0, QUAIL_ROOT)
sys.path.insert(0, os.path.join(HERE, 'penn'))

import quail  # noqa: E402
import provenance  # noqa: E402

REPOSITORY = 'contextlab/data'
QUAIL_URL = 'https://github.com/ContextLab/quail'
ARCHIVE_PAGE = 'https://memory.psych.upenn.edu/Data_Archive'
ARCHIVE_PAGE_WAYBACK = ('http://web.archive.org/web/20261017171524/'
                        'https://memory.psych.upenn.edu/Data_Archive')
MANIFEST = os.path.join(QUAIL_ROOT, 'quail', 'data', 'datasets_index.json')
DATASETS_PY = os.path.join(QUAIL_ROOT, 'quail', 'datasets.py')
MANIFEST_KEYS = ('file', 'sha256', 'size', 'doi', 'citation', 'description')
SOURCES_CHECK = 'scripts/penn/check_sources.py'

# What each study is (factual; the numbers, conditions and design are taken from the eggs).
EXPERIMENT = {
    'HealKaha16': 'PEERS, younger and older adults: free recall of word lists.',
    'LohnEtal15': 'PEERS, immediate free recall and externalized free recall; in externalized '
                  'free recall rejected responses are kept in the recall sequence and flagged.',
    'HealEtal14a': 'PEERS sessions 1-14: free recall of word lists.',
    'HealKaha14': 'PEERS sessions 1-7: free recall of word lists.',
    'MillEtal13': 'Free recall of items delivered in a virtual town.',
    'PolyEtal11': 'Free recall of uncategorized and categorized lists, and recall by category of '
                  'categorized lists, intermixed in a pseudorandom order within sessions; lists '
                  'are in the order they were run.',
    'PolyEtal09b': 'Free recall of lists studied with size or animacy encoding tasks; practice '
                   'lists are included and flagged.',
    'PolyEtal09a': 'Free recall with encoding tasks (the source file is undocumented).',
    'KleiEtal05': 'Multi-trial free recall (two conditions) and serial recall, 5 study-test '
                  'attempts per list.',
    'HowaKaha99': 'Experiment 1, immediate and delayed free recall; Experiment 2, '
                  'continuous-distractor free recall with 4 inter-presentation intervals (the '
                  'archive README gives them as 0, 2, 8 and 16 s, the paper as 0, one problem '
                  '(about 2.5 s), 8 and 16 s, p. 930); lists are in the order they were run '
                  '(session, trial). The paper reports 63 '
                  'participants in Experiment 1 (p. 927); the archive holds 62, and no reason is '
                  'given.',
    'KahaEtal02': 'Experiment 1, immediate free recall, and Experiment 2, delayed free recall, '
                  'young and older adults. The paper reports a separate sample for each '
                  'experiment (pp. 534, 536) and does not state whether participants overlap; 13 '
                  'subject numbers are shared between the young-adult files of the two '
                  'experiments, which is unresolved.',
    'HowaEtal07a': 'Free recall of lists that contain a twice-presented word.',
    'ZaroEtal06': 'Experiments 1-3 (Experiment 2 with young and older adults): free recall of '
                  'lists with items repeated across lists. The paper reports a separate sample '
                  'for each experiment (pp. 795, 797, 799) and does not state whether '
                  'participants overlap.',
    'GoloEtal08': 'Free and serial recall, young and older adults; practice lists included.',
    'LohnKaha14': 'PEERS sessions 9-16, recall sequences only.',
    'Murd62a': 'Free recall in the six conditions of Murdock (1962) (list length 10, 15, 20, 30 '
               'or 40 words, presented at 1 or 2 s per word), recall sequences only, as compiled '
               'in the archive of Lohnas & Kahana (2014).',
}

# Order in which the within-subject conditions (meta['listgroup'] labels) of a study are
# listed; labels of other studies are listed in order of first appearance.
LIST_GROUP_ORDER = {
    'HowaKaha99': ['immediate', 'delayed', 'ipi0s', 'ipi2s', 'ipi8s', 'ipi16s'],
    'PolyEtal11': ['fr-uncategorized', 'fr-categorized', 'cued'],
}


def list_groups(meta):
    """The listgroup labels of an egg (None marks padding lists), in a meaningful order."""
    labels = list(dict.fromkeys(x for row in meta['listgroup'] for x in row if x is not None))
    order = LIST_GROUP_ORDER.get(meta['name'])
    if order is None:
        return labels
    if sorted(order) != sorted(labels):
        raise ValueError('LIST_GROUP_ORDER[%r] is %r but the egg has the labels %r'
                         % (meta['name'], order, labels))
    return list(order)


DESIGN = {'between': 'between subjects', 'within': 'within subject',
          'mixed': 'between and within subjects'}


def conditions_phrase(meta):
    """Conditions and design of an egg of several conditions ('' for one condition)."""
    parts = []
    if meta.get('condition') is not None:
        labels = list(dict.fromkeys(meta['condition']))
        counts = [meta['condition'].count(c) for c in labels]
        parts.append("between-subject conditions (meta['condition']): %s"
                     % ', '.join('%s (%d subjects)' % (c, n) for c, n in zip(labels, counts)))
    if meta.get('listgroup') is not None:
        labels = list_groups(meta)
        parts.append("within-subject conditions (meta['listgroup']): %s" % ', '.join(labels))
    if not parts:
        return ''
    return 'Design: %s; %s. ' % (DESIGN[meta['design']], '; '.join(parts))


# Eggs of quail/data to host as well (none: by the maintainer's decision the Penn
# conversions replace quail's former 'cmr' and 'murd62' examples).
# file name in quail/data -> (dataset name, cdl.bib key, items, list length text or None, description)
QUAIL_EGGS = {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tracked_path(path):
    """Path of `path` relative to the quail tree if it is a file committed there, else None."""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(QUAIL_ROOT))
    if rel.startswith('..'):
        return None
    try:
        provenance._git('ls-files', '--error-unmatch', rel)
    except Exception:
        return None
    return rel


def lists_phrase(n_lists):
    lo, hi = min(n_lists), max(n_lists)
    per = '%d' % lo if lo == hi else '%d-%d' % (lo, hi)
    return '%s lists per subject (%d lists in all)' % (per, sum(n_lists))


def egg_numbers(egg):
    """Subjects, lists per subject (non-empty lists), list length, recall times, from the egg."""
    n_lists = []
    for s in range(egg.n_subjects):
        pres = egg.pres.loc[s]
        n_lists.append(int(sum(any(isinstance(c, dict) and c.get('item') is not None
                                   and c.get('item') == c.get('item') for c in row)
                               for row in pres.values)))
    lengths = (egg.meta or {}).get('list_length')
    if not isinstance(lengths, list):
        lengths = int(egg.list_length)
    return dict(n_subjects=int(egg.n_subjects), n_lists=n_lists, list_length=lengths,
                recall_times=egg.get_rec_onsets() is not None)


def length_phrase(list_length):
    if isinstance(list_length, list):
        return 'list lengths %s' % ', '.join(str(n) for n in list_length)
    return 'list length %s' % list_length


def citation(sources, key):
    src = sources[key]
    if not src.get('found') or not src.get('crossref_ok'):
        raise ValueError('%s: not verified in sources.json (found=%s, crossref_ok=%s)'
                         % (key, src.get('found'), src.get('crossref_ok')))
    return src['apa'], src['doi']


def build(penn, sources_path, out, only=None, quail_eggs=(), commit=None,
          quail_egg_specs=None, manifest=MANIFEST, allow_dirty=False):
    """Builds the folder `out`.  penn: output folder of convert_all.py (or None for no Penn
    eggs); quail_eggs: file names in quail/data to host, described by quail_egg_specs
    (default QUAIL_EGGS).  Also writes the manifest shipped with quail
    (quail/data/datasets_index.json; manifest=None to skip).  Returns the index.

    commit=None (the command line): the commit is HEAD of the tree, which must have no
    uncommitted changes that affect the output, and the eggs must have been converted at
    that commit; otherwise an error, or with allow_dirty a build marked not reproducible.
    A commit given here is recorded as is (the build is then marked not reproducible)."""
    specs = QUAIL_EGGS if quail_egg_specs is None else quail_egg_specs
    warnings.simplefilter('ignore')
    sources = json.load(open(sources_path))
    table = json.load(open(os.path.join(penn, 'eggs.json'))) if penn else {}
    problems = []
    caller_commit = commit is not None
    if commit is None:
        state = provenance.require_clean(allow_dirty, 'build_hf_dataset.py')
        commit, commit_iso = state['commit'], state['commit_date']
        problems += ['uncommitted change: %s' % p for p in state['dirty']]
    else:
        commit_iso = provenance.commit_date(commit)
        problems.append('commit %s given by the caller, not checked' % commit)
    sources_rel = tracked_path(sources_path)
    if sources_rel is None:
        problems.append('sources file %s is not a committed file of the quail tree'
                        % os.path.basename(sources_path))
    conv = None
    if penn:
        prov_path = os.path.join(penn, 'provenance.json')
        if not os.path.exists(prov_path):
            raise FileNotFoundError('%s: no provenance.json (convert with the current '
                                    'scripts/penn/convert_all.py)' % penn)
        conv = json.load(open(prov_path))
        if not conv['reproducible']:
            problems.append('eggs converted with uncommitted changes: %s'
                            % ', '.join(conv['uncommitted_changes']))
        if conv['quail_commit'] != commit:
            problems.append('eggs converted at quail commit %s, not %s'
                            % (conv['quail_commit'], commit))
    outside = provenance.quail_outside_tree()
    if outside:
        problems.append(outside)
    if problems and not allow_dirty and not caller_commit:
        raise provenance.DirtyTreeError('build_hf_dataset.py: the build would not be '
                                        'reproducible:\n  %s' % '\n  '.join(problems))
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'behavioral'))
    entries = {}

    names = [n for n in table if only is None or n in only]
    for name in names:
        src_path = os.path.join(penn, name + '.egg')
        egg = quail.load_egg(src_path)
        meta = egg.meta
        assert meta['name'] == name, (meta['name'], name)
        key = name.split('-')[0]
        apa, doi = citation(sources, key)
        nums = egg_numbers(egg)
        desc = '%s %s%d subjects, %s, %s; items stored as %s; recall times: %s.' % (
            EXPERIMENT[name], conditions_phrase(meta), nums['n_subjects'],
            lists_phrase(nums['n_lists']), length_phrase(nums['list_length']), meta['items'],
            'yes' if nums['recall_times'] else 'no')
        conditions = (list(dict.fromkeys(meta['condition']))
                      if meta.get('condition') is not None else None)
        groups = (list_groups(meta) if meta.get('listgroup') is not None else None)
        entries[name] = dict(
            citation_key=key, doi=doi, citation=apa, description=desc,
            n_subjects=nums['n_subjects'], n_lists=sum(nums['n_lists']),
            list_length=nums['list_length'], items=meta['items'],
            recall_times=nums['recall_times'], design=meta.get('design', 'one condition'),
            conditions=conditions, list_groups=groups,
            source=dict(kind='Penn Computational Memory Lab data archive',
                        archive=meta['archive'], experiment=meta['experiment'],
                        url=meta['source_url'], wayback_timestamp=meta['wayback_timestamp'],
                        archive_sha256=meta['sha256'],
                        citation_on_archive_page=meta['citation']),
            conversion=dict(script='scripts/penn/convert_all.py',
                            quail_commit=conv['quail_commit'] if conv else None,
                            converter_version=meta.get('converter_version')),
            _path=src_path)

    for old in quail_eggs:
        if only is not None and specs[old][0] not in only:
            continue
        new, key, items, ll_text, text = specs[old]
        # the eggs bundled with the quail that is imported (the source tree's,
        # or an installed one when the script runs outside the repository)
        src_path = os.path.join(os.path.dirname(quail.__file__), 'data', old + '.egg')
        egg = quail.load_egg(src_path)
        apa, doi = citation(sources, key)
        nums = egg_numbers(egg)
        desc = '%s %d subjects, %s, %s; recall times: %s.' % (
            text, nums['n_subjects'], lists_phrase(nums['n_lists']),
            ll_text or length_phrase(nums['list_length']),
            'yes' if nums['recall_times'] else 'no')
        entries[new] = dict(
            citation_key=key, doi=doi, citation=apa, description=desc,
            n_subjects=nums['n_subjects'], n_lists=sum(nums['n_lists']),
            list_length=nums['list_length'], items=items,
            recall_times=nums['recall_times'],
            source=dict(kind='quail repository', url='%s/blob/%s/quail/data/%s.egg'
                        % (QUAIL_URL, commit or 'master', old), former_name=old),
            conversion=dict(script=None, quail_commit=commit),
            _path=src_path)

    for name, e in entries.items():
        dest = os.path.join(out, 'behavioral', name + '.egg')
        shutil.copyfile(e.pop('_path'), dest)
        quail.load_egg(dest)  # must load
        e['folder'] = 'behavioral'
        e['file'] = 'behavioral/%s.egg' % name
        e['sha256'] = sha256(dest)
        e['size'] = os.path.getsize(dest)

    used = {}
    for e in entries.values():
        src = e['source']
        if 'archive' in src:
            used[src['archive']] = dict(url=src['url'], wayback_timestamp=src['wayback_timestamp'],
                                        sha256=src['archive_sha256'])
    names_built = sorted(entries)
    only_args = (' --only ' + ' '.join(names_built)) if only is not None else ''
    commands = [
        'git clone %s.git quail && cd quail && git checkout %s' % (QUAIL_URL, commit),
        'python -m pip install -e . %s' % ' '.join(
            '%s==%s' % (p, v) for p, v in (conv or {}).get('environment', provenance.environment(require_tree=False))
            ['packages'].items() if p != 'quail'),
        'python scripts/penn/fetch_archives.py --archives <archives> --raw <raw>',
        'python scripts/penn/convert_all.py --raw <raw> --out <eggs>%s' % only_args,
        'python scripts/build_hf_dataset.py --penn <eggs> --sources %s --out <out>%s'
        % (sources_rel or '<sources.json>', only_args),
        'python scripts/build_hf_dataset.py --verify <out> <manifest.json>',
    ]
    reproduce = dict(
        instructions='%s/blob/%s/scripts/penn/REPRODUCE.md' % (QUAIL_URL, commit),
        commands=commands,
        conversion_environment=conv['environment'] if conv else None,
        build_environment=provenance.environment(require_tree=False),
        sources=dict(file=sources_rel or os.path.basename(sources_path),
                     sha256=sha256(sources_path), checked_with=SOURCES_CHECK),
        archives=dict(sorted(used.items())),
        problems=problems)
    index = dict(repository=REPOSITORY, built=commit_iso[:10] if commit_iso else None,
                 quail_commit=commit, quail_commit_date=commit_iso,
                 reproducible=not problems, reproduce=reproduce,
                 datasets=dict(sorted(entries.items())))
    with open(os.path.join(out, 'index.json'), 'w') as f:
        json.dump(index, f, indent=1, ensure_ascii=False)
        f.write('\n')
    with open(os.path.join(out, 'index.md'), 'w') as f:
        f.write(index_md(index))
    with open(os.path.join(out, 'README.md'), 'w') as f:
        f.write(card(index))
    if manifest:
        write_manifest(index, manifest)
    return index


def write_manifest(index, path):
    """The manifest shipped with quail: quail.datasets trusts only these checksums."""
    data = dict(repository=index['repository'], built=index['built'],
                quail_commit=index['quail_commit'], reproducible=index['reproducible'],
                datasets={n: {k: e[k] for k in MANIFEST_KEYS} for n, e in index['datasets'].items()})
    with open(path, 'w') as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write('\n')


def set_revision(commit, path=DATASETS_PY):
    """Sets quail.datasets.REVISION to the commit hash of the upload."""
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('not a full commit hash: %r' % commit)
    text = open(path).read()
    new, n = re.subn(r'^REVISION = .*$', 'REVISION = %r' % commit, text, flags=re.M)
    if n != 1:
        raise ValueError('no single REVISION line in %s' % path)
    with open(path, 'w') as f:
        f.write(new)


def index_md(index):
    lines = ['# Index of datasets', '',
             'One entry per file. `index.json` holds the same information in machine-readable form. '
             'There is one dataset per study, named by the citation key of the paper in the '
             '[Context Lab bibliography](https://github.com/ContextLab/CDL-bibliography) (cdl.bib); '
             'citations were checked against Crossref.', '']
    lines += build_md(index, level=2)
    for name, e in index['datasets'].items():
        src = e['source']
        lines += ['## %s' % name, '',
                  '- File: `%s` (%s bytes, sha256 `%s`)' % (e['file'], format(e['size'], ','), e['sha256']),
                  '- DOI: https://doi.org/%s' % e['doi'],
                  '- Citation: %s' % e['citation'],
                  '- Description: %s' % e['description']]
        if src['kind'] == 'quail repository':
            lines.append("- Source: the quail repository (`quail/data/%s.egg`, formerly "
                         "`quail.load_example_data('%s')`)" % (src['former_name'], src['former_name']))
        else:
            lines.append('- Source: Penn data archive, folder `%s`, %s; Wayback Machine copy %s '
                         '(timestamp %s, sha256 `%s`)' % (src['archive'], src['experiment'],
                                                         src['url'], src['wayback_timestamp'],
                                                         src['archive_sha256']))
            lines.append('- Conversion: `%s` at quail commit `%s`' % (
                e['conversion']['script'], e['conversion']['quail_commit']))
        lines.append('')
    return '\n'.join(lines)


def build_md(index, level):
    """Markdown section: how this build was made and how to make it again."""
    h = '#' * level
    r = index['reproduce']
    lines = ['%s Build' % h, '']
    if not index['reproducible']:
        lines += ['**This build is not reproducible and must not be uploaded:**', '']
        lines += ['- %s' % p for p in r['problems']] + ['']
    lines += ['- quail commit: [`%s`](%s/tree/%s) (committed %s)'
              % (index['quail_commit'], QUAIL_URL, index['quail_commit'],
                 index['quail_commit_date']),
              '- Instructions: [scripts/penn/REPRODUCE.md](%s)' % r['instructions']]
    for label, env in (('Conversion', r['conversion_environment']),
                       ('Build', r['build_environment'])):
        if env:
            lines.append('- %s: Python %s, %s' % (label, env['python'], ', '.join(
                '%s %s' % kv for kv in env['packages'].items())))
    lines.append('- Citations: `%s` (sha256 `%s`), cdl.bib fields checked against Crossref with '
                 '`%s`' % (r['sources']['file'], r['sources']['sha256'], r['sources']['checked_with']))
    if r['archives']:
        lines += ['', 'Archives (Wayback Machine copies of the Penn data archive files):', '',
                  '|archive|URL|sha256|', '|-|-|-|']
        lines += ['|%s|%s|`%s`|' % (a, v['url'], v['sha256']) for a, v in r['archives'].items()]
    lines += ['', 'Commands (`<archives>`, `<raw>`, `<eggs>`, `<out>` are empty folders of your '
              'choice):', '', '```']
    lines += r['commands'] + ['```', '']
    return lines


def card(index):
    ds = index['datasets']
    total = sum(e['size'] for e in ds.values())
    n = len(ds)
    size_cat = 'n<1K'
    return '''---
pretty_name: Context Lab data
tags:
- psychology
- memory
- free-recall
- behavioral
- quail
size_categories:
- {size_cat}
---

# Context Lab data

Behavioral data from free-recall experiments, stored as quail eggs (`.egg` files, read with the
Python package [quail]({quail})). This repository holds {n} datasets ({mb:.0f} MB). See [index.md](https://huggingface.co/datasets/contextlab/data/blob/main/index.md) for a description of each dataset.

## Layout

- `behavioral/<name>.egg`: one file per dataset, behavioral (non-EEG) experiments.
- `eeg/`: for EEG experiments. There are no EEG datasets yet.
- [`index.md`](https://huggingface.co/datasets/contextlab/data/blob/main/index.md), `index.json`: for every dataset, the file, its size and sha256, the DOI, the full
  citation, a short description of the data and where they come from.

There is one dataset per study, named by the citation key of the paper in the [Context Lab
bibliography](https://github.com/ContextLab/CDL-bibliography) (cdl.bib), e.g. `Murd62a`. A study
with several conditions is one egg: `egg.meta['condition']` gives the condition of each subject
(between-subject conditions) and `egg.meta['listgroup']` the condition of each list of each
subject (within-subject conditions); `index.md` lists them for each dataset.

## Loading

```python
import quail
quail.datasets.list_datasets()
egg = quail.datasets.load_dataset('PolyEtal09b')

# a study with several conditions: one curve per condition
egg = quail.datasets.load_dataset('Murd62a')
spc = egg.analyze('spc', subjgroup=egg.meta['condition'], listgroup=['average'] * egg.n_lists)
```

`load_dataset` downloads the file once, checks its sha256 against the list of checksums that
ships with quail and caches it
(`QUAIL_DATA_DIR`, otherwise `~/.cache/quail`). A file can also be downloaded directly and read
with `quail.load_egg(path)`.

Each egg has presented items (`egg.pres`), recalled items (`egg.rec`), recall times where the
source has them (`egg.get_rec_onsets()`), and `egg.meta`. The eggs converted from the Penn
archive describe their source and conversion in `egg.meta` (read `conversion_notes`).

## Sources

Most datasets were converted from the behavioral data archive of the Computational Memory Lab,
compiled by Michael Kahana ({page}; archived copy: {wayback}). The archive files were downloaded
from Wayback Machine copies; `index.md` gives the URL and timestamp of each, and the conversion
code is `scripts/penn/` in the quail repository.

The Penn datasets were compiled by Michael Kahana and the University of Pennsylvania Computational
Memory Lab. The datasets have been converted from their public data archive.

If you use a dataset, please cite the paper listed for it in [index.md](https://huggingface.co/datasets/contextlab/data/blob/main/index.md).

The source archive does not state a license.

## Reproducing

The files of this repository can be made again, byte for byte, from the archive files and the
quail commit below; `index.json` (`reproduce`) holds the same information.

{build}'''.format(size_cat=size_cat, quail=QUAIL_URL, n=n, mb=total / 1e6, page=ARCHIVE_PAGE,
           wayback=ARCHIVE_PAGE_WAYBACK, build='\n'.join(build_md(index, level=3)))


def verify(out, manifest=MANIFEST):
    """Compares the files of a built folder with the manifest shipped with quail.  Returns
    the list of differences (empty when every file matches)."""
    data = json.load(open(manifest))
    index = json.load(open(os.path.join(out, 'index.json')))
    bad = []
    on_disk = sorted(os.path.join('behavioral', n)
                     for n in os.listdir(os.path.join(out, 'behavioral')))
    expected = sorted(e['file'] for e in data['datasets'].values())
    if on_disk != expected:
        bad.append('files: %s in the folder, %s in the manifest'
                   % (sorted(set(on_disk) - set(expected)), sorted(set(expected) - set(on_disk))))
    for name, e in sorted(data['datasets'].items()):
        path = os.path.join(out, e['file'])
        if not os.path.exists(path):
            continue
        digest = sha256(path)
        if digest != e['sha256']:
            bad.append('%s: sha256 %s, manifest %s' % (e['file'], digest, e['sha256']))
        ie = index['datasets'].get(name)
        if ie is None or {k: ie[k] for k in MANIFEST_KEYS} != e:
            bad.append('%s: index.json entry differs from the manifest' % name)
    if not index.get('reproducible'):
        bad.append('index.json: "reproducible" is not true')
    if data.get('quail_commit') not in (None, index.get('quail_commit')):
        bad.append('index.json: quail commit %s, manifest %s'
                   % (index.get('quail_commit'), data['quail_commit']))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ['--set-revision']:
        set_revision(argv[1])
        print('quail.datasets.REVISION =', argv[1])
        return 0
    if argv[:1] == ['--verify']:
        manifest = argv[2] if len(argv) > 2 else MANIFEST
        bad = verify(argv[1], manifest)
        for line in bad:
            print('MISMATCH', line)
        print('%s: %s %s' % (argv[1], 'differs from' if bad else 'every file matches', manifest))
        return 1 if bad else 0
    ap.add_argument('--penn', required=True, help='output folder of scripts/penn/convert_all.py')
    ap.add_argument('--sources', required=True,
                    help='scripts/penn/sources.json (cdl.bib, checked with Crossref)')
    ap.add_argument('--out', required=True, help='folder to build (deleted first if it exists)')
    ap.add_argument('--only', nargs='*', help='dataset names to include (default: all)')
    ap.add_argument('--quail-eggs', nargs='*', default=[],
                    help='eggs of quail/data to host (described in QUAIL_EGGS; default none)')
    ap.add_argument('--write-manifest', action='store_true',
                    help='also write quail/data/datasets_index.json (for a new upload)')
    ap.add_argument('--allow-dirty', action='store_true',
                    help='build even if the result is not reproducible (uncommitted changes, eggs '
                         'of another commit); it is then marked so and must not be uploaded')
    args = ap.parse_args(argv)
    index = build(args.penn, args.sources, args.out, only=args.only,
                  quail_eggs=args.quail_eggs, manifest=None, allow_dirty=args.allow_dirty)
    total = sum(e['size'] for e in index['datasets'].values())
    print('%d datasets, %.1f MB -> %s; quail commit %s; reproducible: %s'
          % (len(index['datasets']), total / 1e6, args.out, index['quail_commit'],
             index['reproducible']))
    if args.write_manifest:
        if not index['reproducible']:
            print('ERROR: not writing %s: the build is not reproducible' % MANIFEST,
                  file=sys.stderr)
            return 2
        write_manifest(index, MANIFEST)
        print('wrote', MANIFEST)
    return 0


if __name__ == '__main__':
    sys.exit(provenance.main_guard(main))
