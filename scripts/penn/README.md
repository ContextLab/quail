# Penn Computational Memory Lab archive -> quail eggs

Converters that turn the public free-recall datasets of the Penn Computational Memory Lab
"Data Archive" page into quail eggs (GitHub issue ContextLab/quail#127). The datasets themselves
are not in this repository.

## Where the data come from

Every archive was fetched from a Wayback Machine copy of `memory.psych.upenn.edu/files/...`.
`archives.py` records, for each archive, the citation as it appears on the archive page (five
citations were corrected against the Crossref and PubMed records; its docstring lists them), the
Wayback URL, the Wayback timestamp and the sha256 of the `.tgz` file; the same four values are
written into the `meta` of every egg. `notes/penn/catalog.md` documents the file formats, and
`notes/penn/not_fetched.md` lists the datasets that could not be downloaded.

To get the data again, run `fetch_archives.py` (it downloads each `source_url` of `archives.py`,
checks its sha256, and unpacks each archive into its own folder named after the archive, the
key of `ARCHIVES`):

    python scripts/penn/fetch_archives.py --archives <archives> --raw <raw>


    <raw>/HowaKaha99/...   <raw>/PolyEtal09/...   <raw>/HealEtal14/...   and so on

Treat the archives as untrusted input: list them before unpacking, unpack with Python `tarfile`
and `filter="data"`, and do not run anything from inside the unpacked folders. The converters only
read the files (`scipy.io.loadmat` for `.mat`, which are all MATLAB v5, and plain text otherwise).

## Running

    python scripts/penn/convert_all.py --raw <raw> --out <dir>            # everything (about 3 min)
    python scripts/penn/convert_all.py --raw <raw> --out <dir> --only PolyEtal09b Murd62a
    python scripts/penn/plot_checks.py --eggs <dir> --out check.png [--only NAME ...] [--by KEY]

`convert_all.py` writes `<dir>/<name>.egg` and `<dir>/eggs.json` (egg name -> archive, experiment,
citation and the validation numbers). For every egg it

1. reads the raw files into trials (`matstruct.py`, `textblock.py`, `slfiles.py`, `positions.py`),
2. builds the egg (`common.build_egg`),
3. compares the egg with numbers computed directly from the raw recall codes
   (`common.validate`): subjects, lists per subject, list length, number of responses, recall
   probability per subject (`egg.analyze('accuracy')`), serial position curve per subject
   (`egg.analyze('spc')`), number of intrusions and number of repeats; a mismatch is an error,
4. saves the egg, loads it back with `quail.load_egg` and checks that nothing changed.

The conversion refuses to run when the quail tree has uncommitted changes that affect the eggs
(`--allow-dirty` overrides; the eggs are then marked not reproducible in
`<dir>/provenance.json`). `REPRODUCE.md` describes how the hosted copy is built and how to
rebuild it byte for byte.

`plot_checks.py` draws the serial position curve and lag-CRP of each egg with `quail.plot`.

Tests: `tests/test_penn_converters.py`. The parsing helpers are tested on short excerpts of the
real files; the end-to-end tests need the data:

    QUAIL_PENN_RAW=<raw> pytest tests/test_penn_converters.py

## Files

|file|what|
|-|-|
|`convert_all.py`|entry point|
|`fetch_archives.py`|downloads, checks and unpacks the archives|
|`provenance.py`|quail commit, uncommitted changes, package versions of a build|
|`sources.json`, `check_sources.py`|citations of the hosted datasets (cdl.bib, checked against Crossref) and the script that made them|
|`REPRODUCE.md`|how to rebuild the hosted datasets byte for byte|
|`specs.py`|one entry per egg (archive, experiment, loader) and the list of experiments not converted, with reasons|
|`archives.py`|citation, Wayback URL, timestamp and sha256 of each archive|
|`common.py`|trials -> egg, validation against the raw codes, save/reload check|
|`matstruct.py`|"behavioral toolbox" `.mat` structs (one row per trial)|
|`textblock.py`|5-line text blocks, and the 7-line variant of ZaroEtal06|
|`slfiles.py`|`.sl` column files (GoloEtal08)|
|`positions.py`|LohnKaha14b, recall sequences only (includes Murdock 1962)|
|`plot_checks.py`|SPC and lag-CRP figures for checking by eye|

## What an egg holds

- One egg per study, named by the citation key of the source paper in the Context Lab
  bibliography (cdl.bib). `specs.PARTS` lists the parts of the archive that are read on their
  own (a file, a struct, a group of files), named `<cdl.bib key>-<label>`; a study of several
  parts (`specs.STUDIES`) is one egg built from all of them. Parts that hold different people
  (between-subject conditions) add subjects, and `meta['condition']` gives the condition of each
  subject; parts that hold the same people (within-subject conditions) add lists to those
  subjects, and `meta['listgroup']` gives the condition of each list of each subject (`None` for
  the empty rows of subjects with fewer lists). `meta['design']` is `between`, `within` or
  `mixed`, and the first `conversion_notes` say how the archive shows the design (subject
  identifiers and file organization) and name the parts; the notes of a part are prefixed with
  its label. Subjects of different between-subject conditions are different subjects of the egg
  even where their files use the same subject number (`meta['subjects']` keeps the numbers).
  A study whose conditions have different list lengths (`Murd62a`) has shorter lists padded
  with empty positions; `meta['list_length']` is then the list of lengths. The tests check that
  the analyses of the combined egg, grouped by condition and list group, equal those of each part
  converted alone.
- `pres`: `{'item': ..., 'temporal': 0-based serial position, ...features}`. Items are words where
  the archive has them, otherwise item codes as strings, otherwise (positions-only data) the
  serial position `'1'..'N'`; `meta['items']` says which (`words`, `codes`, `positions`).
  `itemno` is the item number of the source where items are words taken from a numbered pool.
  List-level values (session, condition, ...) are repeated on every item of the list.
- `rec`: the presented item's dict plus `recall_type` (`correct`, `prior-list`, `extra-list`, or
  `intrusion` when the source does not code the kind), `intrusion_lag` (lists back, prior-list
  intrusions only) and dataset-specific keys. An intrusion whose word is unknown is the item
  `'<intrusion>'`. Repeats are kept as repeated recalls. Nothing the source records is dropped.
- `rec_onsets` (seconds from the start of the recall period) where the source has recall times.
  Negative or decreasing times of the source are kept; `meta['time_checks']` counts them.
- `meta`: `name`, `archive`, `experiment`, `citation`, `source_url`, `wayback_timestamp`,
  `sha256`, `n_subjects`, `list_length`, `n_lists_per_subject`, `subjects` (the original subject
  labels; the egg numbers subjects 0..n-1 in order of first appearance), `lists` (for every
  subject, the list-level fields of each list), `items`, `conversion_notes` (read these: codes,
  skipped material, disagreements between README and data), `time_checks`, `converter_version`.
- `date_created`: the time of the archive's Wayback snapshot (not of the conversion), so that the
  egg file is the same every time it is made.
- Subjects with fewer lists than others have empty rows at the end (quail pads them); analyses
  give NaN for those rows.
- `egg.subjgroup`/`egg.listgroup` are not set: pass `subjgroup=egg.meta['condition']` or
  `listgroup=egg.meta['listgroup']` to the analyses. To analyze by another list-level field, build a per-subject
  listgroup from `meta['lists']`, as `plot_checks.py --by` does:

      groups = [[str(l['condition']) for l in lists] + ['(no list)'] * (egg.n_lists - len(lists))
                for lists in egg.meta['lists']]
      egg.analyze('spc', listgroup=groups)

- Some eggs mix kinds of lists that should not be averaged together: `KleiEtal05` (two free-recall
  conditions and serial recall, 5 study-test attempts per list), `GoloEtal08` (free and serial
  recall, practice lists included), `HowaKaha99` (Exp. 2: 4 distractor conditions), `HowaEtal07a`
  (lists with a twice-presented word), `PolyEtal09b` (practice lists included, flagged in
  `meta['lists']`), `LohnEtal15` (condition `efr`: rejected responses are in the recall sequence, flagged by
  `rejected`).

## Eggs

|egg|archive|experiment|conditions (design)|
|-|-|-|-|
|`HealKaha16`|HealKaha15|PEERS younger and older adults|`young`, `older` (between)|
|`LohnEtal15`|LohnEtal15|PEERS immediate and externalized free recall (L13)|`ifr`, `efr` (between)|
|`HealEtal14a`|HealEtal14|PEERS sessions 1-14||
|`HealKaha14`|HealKaha14|PEERS sessions 1-7||
|`MillEtal13`|MillEtal12a|items delivered in a virtual town||
|`PolyEtal11`|PolyEtal11|categorized lists: free recall and recall by category|lists `fr-uncategorized`, `fr-categorized`, `cued` (within; the archive's `rec_task` 1-3), in the order they were run|
|`PolyEtal09b`|PolyEtal09|size/animacy encoding tasks (Psychological Review CMR paper)||
|`PolyEtal09a`|PolyEtalTulv|encoding tasks (Neuropsychologia paper; undocumented file)||
|`KleiEtal05`|KleiEtal05|multi-trial free recall and serial recall||
|`HowaKaha99`|HowaKaha99|immediate, delayed, continuous-distractor free recall|`exp1`, `exp2` (between); lists `immediate`, `delayed`, `ipi0s`, `ipi2s`, `ipi8s`, `ipi16s` (within), in the order they were run (session, trial). The paper reports 63 Exp. 1 participants (p. 927); the archive holds 62, no reason given|
|`KahaEtal02`|KahaEtal02|immediate (Exp. 1) and delayed (Exp. 2) free recall|`exp1-young`, `exp1-older`, `exp2-young`, `exp2-older` (between). The paper reports each experiment's sample separately (pp. 534, 536) and does not state whether they overlap; 13 subject numbers are shared between the Exp. 1 and Exp. 2 young-adult files (unresolved)|
|`HowaEtal07a`|HowaEtal07|lists with a repeated word||
|`ZaroEtal06`|ZaroEtal06|items repeated across lists|`exp1`, `exp2-young`, `exp2-older`, `exp3` (between). The paper reports a separate sample for each experiment (pp. 795, 797, 799) and does not state whether they overlap|
|`GoloEtal08`|GoloEtal08|free and serial recall|`young`, `older` (between)|
|`LohnKaha14`|LohnKaha14b|PEERS sessions 9-16, positions only||
|`Murd62a`|LohnKaha14b|the six conditions of Murdock (1962), positions only|`ll10-2s`, `ll15-2s`, `ll20-2s`, `ll20-1s`, `ll30-1s`, `ll40-1s` (between)|

The archive column is the archive's folder name on the Penn page, which is not always the cdl.bib
key. The citation of each egg is `meta['citation']` (= `archives.py`, as the archive page gives
it); `scripts/build_hf_dataset.py` writes the cdl.bib-verified citations into the index of the
hosted copy (Hugging Face `contextlab/data`, `behavioral/`).
