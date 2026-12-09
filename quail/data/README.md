# Example data

This folder contains example datasets for use with the quail package.

## Datasets

### Ziman et al. (2018) - Free recall with automatic speech transcription

The `automatic.egg` and `manual.egg` files contain data from:

> Ziman, K., Heusser, A. C., Fitzpatrick, P. C., Field, C. E., & Manning, J. R. (2018). Is automatic speech-to-text transcription ready for use in psychological experiments? *Behavior Research Methods*, 50(6), 2597-2605. https://doi.org/10.3758/s13428-018-1037-4

A description of the data format, along with documentation for loading in the data and carrying out the analyses from the paper may be found [here](https://cdl-quail.readthedocs.io/en/latest/tutorial.html).

### Polyn et al. (2009) and Murdock (1962): hosted data

Earlier versions of quail bundled the data of Polyn, Norman & Kahana (2009, *Psychological Review*) as `cmr.egg` and the data of Murdock (1962, *Journal of Experimental Psychology*) as `murd62.egg`. They are no longer in this folder: these and other free recall datasets are hosted in the Hugging Face repository [contextlab/data](https://huggingface.co/datasets/contextlab/data) and downloaded (once, then cached) with `quail.datasets`:

```python
import quail
quail.datasets.list_datasets()                     # names of the hosted datasets
egg = quail.datasets.load_dataset('PolyEtal09b')   # Polyn, Norman & Kahana (2009)
```

| Former name | Hosted datasets |
|-|-|
| `cmr` | `PolyEtal09b` (features `task`, `task_rt`, `listtype`, `itemno`, `session`, `temporal`; with intrusions, repeated recalls and recall times) |
| `murd62` | `Murd62a`: the six conditions in one egg (list length 10 to 40, presentation rate 1 or 2 s per item); `egg.meta['condition']` gives the condition of each subject |

There is one hosted dataset per study. `quail.datasets.dataset_info(name)` gives the citation and a description of each dataset (its conditions and whether they varied between or within subjects), and `egg.meta` describes the conversion from the source archive. The [Datasets page](https://cdl-quail.readthedocs.io/en/latest/datasets.html) of the documentation lists them all.

### Manning et al. (2023) - Feature and order manipulations in free recall (FRFR)

The `frfr.egg` file contains behavioral data from:

> Manning, J. R., Whitaker, E. C., Fitzpatrick, P. C., Lee, M. R., Frantz, A. M., Bollinger, B. J., Romanova, D., Field, C. E., & Heusser, A. C. (2023). Feature and order manipulations in a free recall task affect memory for current and future lists. *PsyArXiv*. https://doi.org/10.31234/osf.io/erzfp

452 subjects, each of whom studied and recalled 16 lists of 16 words, in 11 conditions (named as in the paper): `feature-rich` (67 subjects), `reduced` (61), `reduced (early)` (42), `reduced (late)` (41), `category` (30), `size` (30), `length` (30), `first letter` (30), `color` (31), `location` (30) and `adaptive` (60). It was built by `scripts/make_frfr_egg.py` from the eggs that [ContextLab/FRFR-analyses](https://github.com/ContextLab/FRFR-analyses) uses (`code/dataloader.py`).

Each item is a word (`item`) with the features of the `automatic` data: `category` (e.g. `FRUITS`), `size` (`small` or `large`), `firstLetter`, `wordLength`, `color` (RGB values) and `location` (onscreen position), and `temporal` (serial position, counted from 0; NaN for a recalled word that was not on the list). The egg's meta data hold, for each subject, the condition (`meta['condition']`), a label for each list (`meta['listgroup']`: `early` for lists 1-8 and `late` for lists 9-16; in the adaptive condition `init`, `random`, `destabilize` or `stabilize`) and the source file and index (`meta['source']`).

```python
import quail
egg = quail.load_example_data('frfr')
# each subject's lists, by label
spc = egg.analyze('spc', listgroup=egg.meta['listgroup'])
```

Subjects can also be grouped by condition (`subjgroup=egg.meta['condition']`), except in the adaptive condition, whose subjects got the batches of lists in different (counterbalanced) orders.

### Heusser et al. (2021) - Recalls of a television episode (naturalistic)

The `naturalistic.egg` file contains the data of:

> Heusser, A. C., Fitzpatrick, P. C., & Manning, J. R. (2021). Geometric models reveal behavioural and neural signatures of transforming naturalistic experiences into episodic memories. *Nature Human Behaviour*, 5, 905-919. https://doi.org/10.1038/s41562-021-01051-6

17 subjects watched the first episode of BBC's *Sherlock* and then recounted it aloud (the experiment of Chen et al., 2017, *Nature Neuroscience*, https://doi.org/10.1038/nn.4450). A topic model and a hidden Markov model turned the video into 30 events and each recall into 10 to 29 events, each a 100-dimensional topic vector. It was built by `scripts/make_naturalistic_egg.py` from `data/processed/video_events.npy` and `recall_events.npy` of [ContextLab/sherlock-topic-model-paper](https://github.com/ContextLab/sherlock-topic-model-paper) at commit `81f90b8`.

Each subject has one list. Presented items: the video events (`item` and `temporal` = the event's index, `topics` = its topic vector). Recalled items: the subject's recall events in order (`topics` = the recall event's topic vector; `item` and `temporal` = the index of the video event it correlates with most, the paper's matching rule). The distance function of `topics` is `correlation`, as in the paper:

```python
import quail
egg = quail.load_example_data('naturalistic')
spc = egg.analyze('spc', match='best', features=['topics'])
```
