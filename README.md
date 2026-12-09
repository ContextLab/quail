[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1003184.svg)](https://doi.org/10.5281/zenodo.1003184)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.00424/status.svg)](https://joss.theoj.org/papers/10.21105/joss.00424)
[![Tests](https://github.com/ContextLab/quail/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/ContextLab/quail/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/quail.svg)](https://pypi.org/project/quail/)
[![Documentation Status](https://readthedocs.org/projects/cdl-quail/badge/?version=latest)](https://cdl-quail.readthedocs.io/en/latest/?badge=latest)

![Quail logo](images/Quail_Logo_small.png)

<h2>Overview</h2>

Quail is a Python package that facilitates analyses of behavioral data from memory experiments.  (The current focus is on free recall experiments.)  Key features include:
- Serial position curves (probability of recalling items presented at each presentation position)
- Probability of Nth recall curves (probability of recalling items at each presentation position as the Nth recall in the recall sequence)
- Lag-Conditional Response Probability curves (probability of transitioning between items in the recall sequence, as a function of their relative presentation positions)
- Clustering metrics (e.g. single-number summaries of how often participants transition from recalling a word to another related word, where "related" can be user-defined.)
- Recall timing analyses (inter-response times by output position and by lag)
- Precision and distinctiveness of recall for naturalistic stimuli
- Many nice plotting functions
- Convenience functions for loading in data
- Automatically parse speech data (audio files) using OpenAI Whisper, with the onset and offset time of each word

The intended user of this toolbox is a memory researcher who seeks an easy way to analyze and visualize data from free recall psychology experiments.

The toolbox name is inspired by Douglas Quail, the main character from the Philip K. Dick short story [_We Can Remember It for You Wholesale_](https://en.wikipedia.org/wiki/We_Can_Remember_It_for_You_Wholesale) (the inspiration for the film [_Total Recall_](https://en.wikipedia.org/wiki/Total_Recall_(1990_film))).

<h2>Try it!</h2>

Work through the [tutorials](https://cdl-quail.readthedocs.io/en/latest/tutorial.html): they are Jupyter notebooks, and each can be opened in Google Colab with the badge at its top.

<!-- Click the badge to launch a binder instance with example uses:

[![Binder](http://mybinder.org/badge.svg)](http://mybinder.org:/repo/contextlab/quail-example-notebooks)

or -->

<h2>Installation</h2>

quail needs Python 3.10 or later. To install quail in the recommended way, run:

```bash
pip install quail
```

This will install quail with basic functionality. Some features need further packages, which are grouped into "extras":

| Extra | Installs | Needed for |
|-|-|-|
| `speech-decoding` | openai-whisper | `quail.decode_speech` |
| `efficient-learning` | sqlalchemy | `quail.loadEL` |
| `legacy` | h5py, hdf5plugin | loading eggs saved by quail 0.2.x |
| `docs` | sphinx, furo, nbsphinx, nbclient, nbformat, ipykernel | building the documentation |
| `test` | pytest, pytest-cov | running the tests |

To install with speech decoding dependencies (Note: you will still need to install ffmpeg manually on your computer since it is not pip installable. For instructions, see [here](https://cdl-quail.readthedocs.io/en/latest/tutorial/speech_decoding.html)):

```bash
pip install "quail[speech-decoding]"
```

For CDL users, you can install speech decoding and efficient learning capabilities like this:

```bash
pip install "quail[speech-decoding,efficient-learning]"
```

If a package of the `speech-decoding`, `efficient-learning` or `legacy` extra is missing when a function first needs it, quail installs it at that point. To turn that off, call `quail.set_autoinstall(False)` or set the environment variable `QUAIL_AUTO_INSTALL=0`; a missing package then raises an `ImportError` that names the `pip install` command to run.

To install directly from this repo (not recommended, but you'll get the "bleeding edge" version of the code):

```bash
git clone https://github.com/ContextLab/quail.git
```

Then, navigate to the folder and type:

```bash
pip install -e .
```

(this assumes you have [pip](https://pip.pypa.io/en/stable/installation/) installed on your system)

<h2>Requirements</h2>

+ python>=3.10
+ numpy>=2.0.0
+ scipy>=1.10.0
+ matplotlib>=3.5.0
+ seaborn>=0.13.0
+ pandas>=2.2.2
+ joblib>=1.3.0
+ snoozy>=0.1.0

These are installed by `pip install quail` and by `pip install -e .`. The tests need the `test` extra (`pip install -e ".[test]"`).

<h2>Documentation</h2>

Check out our readthedocs: [here](https://cdl-quail.readthedocs.io/en/latest/).

We also have a repo with example notebooks from the paper [here](https://github.com/ContextLab/quail-example-notebooks).


<h2>Citing</h2>

Please cite as:

Heusser AC, Fitzpatrick PC, Field CE, Ziman K, Manning JR (2017) Quail: A Python toolbox for analyzing and plotting free recall data. _The Journal of Open Source Software_, _2_(18) https://doi.org/10.21105%2Fjoss.00424

Here is a bibtex formatted reference:

```
@ARTICLE {HeusEtal2017b,
	doi = {10.21105/joss.00424},
	url = {https://doi.org/10.21105%2Fjoss.00424},
	year = 2017,
	publisher = {The Open Journal},
	volume = {2},
	number = {18},
	author = {Andrew C. Heusser and Paxton C. Fitzpatrick and Campbell E. Field and Kirsten Ziman and Jeremy R. Manning},
	title = {Quail: A Python toolbox for analyzing and plotting free recall data},
	journal = {The Journal of Open Source Software}
}
```

<h2>Contributing</h2>

(Some text borrowed from Matplotlib contributing [guide](https://matplotlib.org/devdocs/devel/contributing.html).)

<h3>Submitting a bug report</h3>

If you are reporting a bug, please do your best to include the following:

1. A short, top-level summary of the bug. In most cases, this should be 1-2 sentences.
2. A short, self-contained code snippet to reproduce the bug, ideally allowing a simple copy and paste to reproduce. Please do your best to reduce the code snippet to the minimum required.
3. The actual outcome of the code snippet
4. The expected outcome of the code snippet

<h3>Contributing code</h3>

The preferred way to contribute to quail is to fork the main repository on GitHub, then submit a pull request.

+ If your pull request addresses an issue, please use the title to describe the issue and mention the issue number in the pull request description to ensure a link is created to the original issue.

+ All public methods should be documented on our [readthedocs](https://cdl-quail.readthedocs.io/en/latest/api.html) API page.

+ Each high-level plotting function should have a simple example in the examples folder. This should be as simple as possible to demonstrate the method.

+ Changes (both new features and bugfixes) should be tested using `pytest`.  Add tests for your new feature to the `tests/` repo folder.

<h2>Support</h2>

If you have a question, comment or concern about the software, please post a question to [Stack Overflow](https://stackoverflow.com/search?q=quail), or send us an email at contextualdynamics@gmail.com.

<h2>Testing</h2>

To test quail, install it with the `test` extra (`pip install -e ".[test]"`) and run `pytest` in the quail folder

<h2>Examples</h2>

See the [tutorials](https://cdl-quail.readthedocs.io/en/latest/tutorial.html) and the [examples folder](https://github.com/ContextLab/quail/tree/master/examples) for more examples.

<h2>Create an egg!</h2>

Eggs are the fundamental data structure in `quail`.  They are composed of lists of presented words, lists of recalled words, and a few other optional components.

```python
import quail

# presented words
presented_words = [['cat', 'bat', 'hat', 'goat'],['zoo', 'animal', 'zebra', 'horse']]

# recalled words
recalled_words = [['bat', 'cat', 'goat', 'hat'],['animal', 'horse', 'zoo']]

# create egg
egg = quail.Egg(pres=presented_words, rec=recalled_words)
egg.info()
```

<h2>Analyze some data</h2>

```python
# Download a dataset hosted by the Context Lab (free recall data of
# Polyn, Norman & Kahana, 2009); see quail.datasets.list_datasets()
egg = quail.datasets.load_dataset('PolyEtal09b')

# Create listgroup for averaging across lists
listgroup = ['average'] * egg.n_lists

# Analyze accuracy
analyzed_data = egg.analyze('accuracy', listgroup=listgroup)
```

<h2>Plot Accuracy</h2>

```python
analyzed_data = egg.analyze('accuracy', listgroup=listgroup)
analyzed_data.plot(title='Recall Accuracy')
```
![Plot Accuracy](docs/_static/plot_acc.png)

<h2>Plot Serial Position Curve</h2>

```python
analyzed_data = egg.analyze('spc', listgroup=listgroup)
analyzed_data.plot(title='Serial Position Curve')
```
![Plot SPC](docs/_static/plot_spc.png)

<h2>Plot Probability of First Recall</h2>

```python
analyzed_data = egg.analyze('pfr', listgroup=listgroup)
analyzed_data.plot(title='Probability of First Recall')
```
![Plot PFR](docs/_static/plot_pfr.png)

<h2>Plot Lag-CRP</h2>

```python
analyzed_data = egg.analyze('lagcrp', listgroup=listgroup)
analyzed_data.plot(title='Lag-CRP')
```
![Plot Lag-CRP](docs/_static/plot_lagcrp.png)

<h2>Plot Memory Fingerprint</h2>

```python
analyzed_data = egg.analyze('fingerprint', features=['task', 'temporal'], listgroup=listgroup)
analyzed_data.plot(title='Memory Fingerprint')
```
![Plot Fingerprint](docs/_static/plot_fingerprint.png)
