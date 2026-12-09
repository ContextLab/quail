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

To get the data again: download each `source_url` of `archives.py`, check its sha256, and unpack
each archive into its own folder named after the archive (the key of `ARCHIVES`):

    <raw>/HowaKaha99/...   <raw>/PolyEtal09/...   <raw>/HealEtal14/...   and so on

Treat the archives as untrusted input: list them before unpacking, unpack with Python `tarfile`
and `filter="data"`, and do not run anything from inside the unpacked folders. The converters only
read the files (`scipy.io.loadmat` for `.mat`, which are all MATLAB v5, and plain text otherwise).

## Running

    python scripts/penn/convert_all.py --raw <raw> --out <dir>            # everything (about 3 min)
    python scripts/penn/convert_all.py --raw <raw> --out <dir> --only polyn2009a miller2013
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

`plot_checks.py` draws the serial position curve and lag-CRP of each egg with `quail.plot`.

Tests: `tests/test_penn_converters.py`. The parsing helpers are tested on short excerpts of the
real files; the end-to-end tests need the data:

    QUAIL_PENN_RAW=<raw> pytest tests/test_penn_converters.py

## Files

|file|what|
|-|-|
|`convert_all.py`|entry point|
|`specs.py`|one entry per egg (archive, experiment, loader) and the list of experiments not converted, with reasons|
|`archives.py`|citation, Wayback URL, timestamp and sha256 of each archive|
|`common.py`|trials -> egg, validation against the raw codes, save/reload check|
|`matstruct.py`|"behavioral toolbox" `.mat` structs (one row per trial)|
|`textblock.py`|5-line text blocks, and the 7-line variant of ZaroEtal06|
|`slfiles.py`|`.sl` column files (GoloEtal08)|
|`positions.py`|LohnKaha14b, recall sequences only (includes Murdock 1962)|
|`plot_checks.py`|SPC and lag-CRP figures for checking by eye|

## What an egg holds

- One egg per experiment (or per group/condition file where those are between-subject), named
  `<first author><year>[_label]`.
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
- Subjects with fewer lists than others have empty rows at the end (quail pads them); analyses
  give NaN for those rows.
- `subjgroup`/`listgroup` are not set. To analyze by a list-level field, build a per-subject
  listgroup from `meta['lists']`, as `plot_checks.py --by` does:

      groups = [[str(l['condition']) for l in lists] + ['(no list)'] * (egg.n_lists - len(lists))
                for lists in egg.meta['lists']]
      egg.analyze('spc', listgroup=groups)

- Some eggs mix kinds of lists that should not be averaged together: `klein2005` (two free-recall
  conditions and serial recall, 5 study-test attempts per list), `golomb2008_*` (free and serial
  recall, practice lists included), `howard1999_exp2` (4 distractor conditions), `howard2007`
  (lists with a twice-presented word), `polyn2009a` (practice lists included, flagged in
  `meta['lists']`), `lohnas2015_efr` (rejected responses are in the recall sequence, flagged by
  `rejected`).

## Eggs

|egg|archive|experiment|
|-|-|-|
|`healey2016_young`, `healey2016_older`|HealKaha15|PEERS younger / older adults|
|`lohnas2015_ifr`, `lohnas2015_efr`|LohnEtal15|PEERS immediate / externalized free recall (L13)|
|`healey2014a`|HealEtal14|PEERS sessions 1-14|
|`healey2014b`|HealKaha14|PEERS sessions 1-7|
|`miller2013`|MillEtal12a|items delivered in a virtual town|
|`polyn2011_fr`, `polyn2011_cued`|PolyEtal11|categorized lists: free recall / recall by category|
|`polyn2009a`|PolyEtal09|size/animacy encoding tasks|
|`polyn2009b`|PolyEtalTulv|encoding tasks (undocumented file)|
|`klein2005`|KleiEtal05|multi-trial free recall and serial recall|
|`howard1999_exp1_immediate`, `howard1999_exp1_delayed`, `howard1999_exp2`|HowaKaha99|immediate, delayed, continuous-distractor free recall|
|`kahana2002_exp1_young`, `_exp1_older`, `_exp2_young`, `_exp2_older`|KahaEtal02|immediate (Exp. 1) and delayed (Exp. 2) free recall|
|`howard2007`|HowaEtal07|lists with a repeated word|
|`zaromb2006_exp1`, `_exp2_young`, `_exp2_older`, `_exp3`|ZaroEtal06|items repeated across lists|
|`golomb2008_young`, `golomb2008_older`|GoloEtal08|free and serial recall|
|`lohnas2014_peers`|LohnKaha14b|PEERS sessions 9-16, positions only|
|`murdock1962_ll10_pr2`, `_ll15_pr2`, `_ll20_pr2`, `_ll20_pr1`, `_ll30_pr1`, `_ll40_pr1`|LohnKaha14b|the six conditions of Murdock (1962), positions only|

The citation of each egg is `meta['citation']` (= `archives.py`).

## Not converted

`specs.SKIPPED` gives the reason for each. In short:

- HealKaha15 `KahaEtal02_*.mat`, LohnEtal15 `K02_data.mat`: struct copies of Kahana et al. (2002)
  Exp. 1, converted from the original text files instead.
- LohnEtal15 `J08_data.mat` (list-before-last; undocumented codes), `L67_data.mat` (no recall
  sequences).
- LohnKaha14b: the non-Murdock compilations of `data_for_crp` and `data_for_crl`.
- KahaHowa05: no README, and the meaning of the response codes in the spaced-presentation files
  could not be established from the data.
- KahaEtal10: serial learning to criterion with spin lists.
- GoloEtal08 older subject 267: the presented lists are missing.
- PEERS raw logs, KahaEtal05, KahaJaco00: see below.

What the three remaining archives would need:

- PEERS (`PEERS.data.tgz`, 120,119 files): a parser for `session.log` (FR_PRES rows give list,
  word, item number and task; DISTRACTOR and REC_START rows give the conditions) and for the
  per-list `N.par` recall files (ms, item number, word). Prior-list intrusions and repeats are not
  marked and must be derived by comparing with the presented lists; `VV` vocalization rows have
  to be handled; the mapping of DISTRACTOR rows to distractor durations is undocumented; 1,161
  session folders have no log; externalized-recall rejections (sessions 14-19) come from REJECT
  events. The struct archives above already hold cleaned subsets of the same sessions, which
  would serve as a check.
- KahaEtal05: no format description. Per list there are `lst/*.list` (words), `S-L.info`
  (presentation), `par/S-L.par` (time and item code per response, `-5 SPACEBAR` rows for
  rejections) and `.intru` files. Still unknown: how intrusions appear in the `.par` files, what
  the `.bak`/`.excl` files are, and which subject numbers are young or older adults.
- KahaJaco00: serial learning of consonant lists to criterion, typed recall; one block per list
  with a variable number of recall attempts (two lines each: positions typed, key-press times)
  plus a backward test. An egg has one recall per list, so every attempt would be its own list
  with the same items; how a letter that was not on the list is coded is not documented.
