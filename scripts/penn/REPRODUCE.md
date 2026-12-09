# Reproducing the hosted datasets

The Hugging Face dataset repository `contextlab/data` (`README.md`, `index.md`, `index.json`,
`behavioral/<name>.egg`) is built by two scripts of this repository:

1. `scripts/penn/convert_all.py` converts the Penn archive files to eggs, one per study
   (`scripts/penn/specs.py`, `EGGS`; a study of several conditions is one egg, see `README.md`),
2. `scripts/build_hf_dataset.py` copies the eggs and writes the index files and the card.

Every output file depends only on the archive files, `scripts/penn/sources.json` and the quail
commit, so a build can be repeated byte for byte:

- the eggs store the time of the archive's Wayback snapshot as `date_created` (quail would store
  the current time), and nothing else in them depends on when or where the conversion ran;
- the index files and the card hold no build time: `built` is the date of the quail commit, and
  the commands are written with placeholders (`<raw>`, `<eggs>`, `<out>`), not local paths;
- both scripts refuse to run when the quail tree has uncommitted (or untracked) changes in
  `quail/`, `scripts/penn/`, `scripts/build_hf_dataset.py`, `pyproject.toml` or
  `requirements.txt` (`scripts/penn/provenance.py`, `REPRO_PATHS`), and the build refuses eggs
  converted at another commit or with uncommitted changes. `--allow-dirty` runs anyway, for
  trying things out: the result is then marked `"reproducible": false` in `index.json` (and in
  `provenance.json` of the eggs folder), the card and `index.md` say it must not be uploaded, and
  `--write-manifest` refuses it.

`index.json` (`quail_commit`, `reproduce`), `index.md` and the card of a build record the full
quail commit, the Python and package versions (numpy, pandas, scipy, joblib, quail) of the
conversion and of the build, the archive of each dataset (Wayback URL, timestamp, sha256),
`sources.json` with its sha256, and the commands.

## Steps

Use the commit recorded in the hosted `index.json` (`quail_commit`), and the package versions
recorded there (`reproduce.conversion_environment`). `<archives>`, `<raw>`, `<eggs>` and `<out>`
are folders of your choice outside the clone; `<eggs>` and `<out>` should be new.

```bash
git clone https://github.com/ContextLab/quail.git quail
cd quail
git checkout <quail_commit>
python -m pip install -e . numpy==<v> pandas==<v> scipy==<v> joblib==<v>

# 1. download the archive files from the Wayback Machine, check their sha256 against
#    scripts/penn/archives.py and unpack them into <raw>/<archive>/
python scripts/penn/fetch_archives.py --archives <archives> --raw <raw>

# 2. convert (about 3 minutes); writes <eggs>/<name>.egg, eggs.json, provenance.json
python scripts/penn/convert_all.py --raw <raw> --out <eggs>

# 3. build the repository folder
python scripts/build_hf_dataset.py --penn <eggs> --sources scripts/penn/sources.json --out <out>

# 4. compare every egg with the sha256 of the manifest shipped with quail (which
#    quail.datasets checks downloads against).  The manifest of a build is committed after
#    the commit the build ran at, so take it from a later quail, e.g. the default branch:
git show origin/master:quail/data/datasets_index.json > <manifest.json>
python scripts/build_hf_dataset.py --verify <out> <manifest.json>
```

`--verify` prints `every file matches <manifest.json>` and exits with status 0 when the folder
holds exactly the files of the manifest with the same sha256, `index.json` says
`"reproducible": true` and its quail commit is the one of the manifest. (An installed quail has
the manifest too: `python -c "import quail.datasets as d; print(d.MANIFEST_PATH)"`.) To compare the
whole folder with the hosted repository, download it (for example
`hf download contextlab/data --repo-type dataset --revision <REVISION> --local-dir <hosted>`,
with `REVISION` of `quail/datasets.py`) and compare the files, for example with
`diff -r <out> <hosted>` (leave out the `.cache` and `.gitattributes` files that Hugging Face
adds).

`fetch_archives.py` keeps an archive file that is already in `<archives>` when its sha256 is
right, and leaves an existing `<raw>/<archive>` folder alone (it does not check what is in it:
unpack into a new folder to be sure). The archives are untrusted input; the script lists every
member before unpacking, refuses absolute paths, `..` and links leaving the folder, and unpacks
with `tarfile` and `filter="data"`.

## Making a new upload

From a clean tree, after committing the code changes:

```bash
python scripts/penn/convert_all.py --raw <raw> --out <eggs>
python scripts/build_hf_dataset.py --penn <eggs> --sources scripts/penn/sources.json --out <out> --write-manifest
git add quail/data/datasets_index.json && git commit -m "..."   # the manifest of this build
# upload <out> to contextlab/data, then
python scripts/build_hf_dataset.py --set-revision <commit hash of the upload>
```

The index records the commit the build ran at; the manifest commit comes after it (the manifest
is an output and is not checked for uncommitted changes).

## Citations

`scripts/penn/sources.json` holds the bibliographic data of each citation key: the fields of
cdl.bib (the [Context Lab bibliography](https://github.com/ContextLab/CDL-bibliography)) and
the result of a Crossref lookup of each DOI (`crossref_ok`: title and year agree). It was made
with `scripts/penn/check_sources.py` from cdl.bib at CDL-bibliography commit
`b51c96e73aeb9054dcccfb34464a0845c7cce1f7` (branch `add-polyn-2009-cmr`). To check the file
against cdl.bib without network access:

```bash
python scripts/penn/check_sources.py --bib <cdl.bib> --compare scripts/penn/sources.json
```

and to redo the Crossref lookup: `python scripts/penn/check_sources.py --bib <cdl.bib> --out <dir>`.
