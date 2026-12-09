.. _whats_new:

What's new in 0.3.0
===================

This page lists the changes between quail 0.2.2 and quail 0.3.0. Numbers in
parentheses are issue numbers in the
`issue tracker <https://github.com/ContextLab/quail/issues>`_.

New features
------------

Recall timing
~~~~~~~~~~~~~

- An egg can hold recall and presentation times: the ``rec_onsets``,
  ``rec_offsets``, ``pres_onsets`` and ``pres_offsets`` arguments of
  :class:`quail.Egg`, with the matching ``get_...`` methods. The times are
  kept when eggs are cracked, stacked, saved and loaded (#86).
- Two analyses use recall times: ``'irt'`` (inter-response time by output
  transition) and ``'lagcrl'`` (conditional response latency by lag), with
  the option ``irt_from='onset'`` or ``'offset'``. Both can be plotted.
- :func:`quail.decode_speech` returns each decoded word with its onset and
  offset, writes transcripts as ``WORD,ONSET,OFFSET`` lines, and reads a saved
  transcript instead of decoding the file again unless ``overwrite=True``
  (#71, #87). :func:`quail.load_transcript` reads such a transcript.

Analyses
~~~~~~~~

- ``distance=`` in :func:`quail.analyze` takes a name, a function or a
  dictionary feature -> distance, and by default uses the egg's own
  ``dist_funcs``. Names of metrics of ``scipy.spatial.distance.cdist`` are
  accepted, and :meth:`quail.Egg.reset_dist_funcs` restores the defaults
  (#108).
- ``posgroup=`` computes accuracy separately for groups of presentation
  positions (#52).
- ``listgroup`` can be a dictionary describing counterbalancing orders (#34).
- ``analysis`` can be a function of your own, run once per list (#31).
- ``analysis`` and ``egg`` can be lists; the result is then a list (or nested
  list) of results (#51).
- :meth:`quail.FriedEgg.summary` returns the mean, standard deviation,
  standard error and count of each column (#97).
- ``'precision'`` and ``'distinctiveness'`` analyses for eggs with vector
  features, such as the ``naturalistic`` example data (#116).
- ``ts=`` limits the lags of the lag-CRP and lag-CRL.
- ``match='smooth'`` is defined for the ``accuracy``, ``spc``, ``pfr``,
  ``pnr`` and ``lagcrp`` analyses: every recalled item counts as a recall of
  every presented item of its list, with a weight proportional to the
  similarity of the two. Two new arguments of :func:`quail.analyze` set the
  similarity: ``similarity=`` (``'correlation'``, ``'cosine'``, ``'exp'`` or a
  function; by default it follows from the distance in effect for each
  feature) and ``tau=`` (the rate of the ``'exp'`` similarity,
  ``exp(-tau * distance)``; by default scaled to the data, see below). The
  other analyses raise a
  ``ValueError`` for ``match='smooth'``. See :doc:`tutorial/naturalistic` and
  "Results that change" below.
- The feature that quail adds to every item for its serial position is named
  ``temporal``, as in quail 0.2.2. Development versions after 0.2.2 named it
  ``Temporal``. Items, distance functions and fingerprint results that use
  that name are converted when an egg or a fried egg is loaded and when an
  egg is made, and eggs are saved with ``temporal``. Where feature names are
  passed as arguments (``features=``, ``dist_funcs``, ``distance=``, the
  features of a :class:`quail.Fingerprint` or
  :class:`quail.OptimalPresenter`, ``order=`` in a fingerprint plot),
  ``'Temporal'`` is still accepted and gives a ``DeprecationWarning``. If the
  items of an egg have both names with different values, ``temporal`` is kept
  when it is the serial position of the items (with a warning that the
  ``Temporal`` values were dropped); otherwise a ``ValueError`` is raised.

Example data
~~~~~~~~~~~~

- ``quail.load_example_data('naturalistic')`` holds the data of the
  *Sherlock* study of Heusser, Fitzpatrick & Manning (2021, *Nature Human
  Behaviour*): 17 subjects, 30 video events and each subject's recall
  events, as topic vectors compared by correlation distance, with recall
  events matched to video events as in the paper's code. The egg bundled
  before (34 events per video, compared by euclidean distance) was not the
  paper's data. Results on ``naturalistic`` therefore differ from those of
  0.2.2 because the data differ; the comparisons with 0.2.2 below use the
  old egg for both versions. The lag-CRP published in that paper was
  computed with quail 0.2.0 (lag +1: .178); the standard lag-CRP definition
  of 0.3.0 (see "Lag-CRP: which transitions count" below) gives .248 on the
  same data.
- Hosted datasets: :mod:`quail.datasets` downloads free recall datasets
  from the Hugging Face repository ``contextlab/data``, one dataset per
  study, named by the citation key of its paper (16 studies converted from
  the data archive of the University of Pennsylvania Computational Memory
  Lab; see :doc:`datasets`). A study with several conditions is one egg:
  ``egg.meta['condition']`` gives the condition of each subject and
  ``egg.meta['listgroup']`` the condition of each list where conditions
  varied within subjects.
- ``quail.load_example_data('cmr')`` and ``quail.load_example_data('murd62')``
  raise an error that names their replacements: these data are now
  downloaded with ``quail.datasets``, as
  ``quail.datasets.load_dataset('PolyEtal09b')`` (Polyn, Norman & Kahana,
  2009) and ``quail.datasets.load_dataset('Murd62a')`` (Murdock, 1962; the
  six conditions in one egg). The hosted Murdock data keep intrusions as
  intrusions; the former ``murd62`` egg had turned some of them into
  recalls of the last item of the list.
- ``quail.load_example_data('frfr')`` was rebuilt from the data of
  Manning et al. (2023, PsyArXiv), 452 subjects. Feature names are those of
  the ``automatic`` data (``category``, ``size``, ``firstLetter``,
  ``wordLength``, ``color``, ``location``) instead of Title-case names, and
  the condition and list labels are no longer item features (the old egg had
  a ``Condition`` feature): they are in ``egg.meta['condition']`` (one per
  subject) and ``egg.meta['listgroup']`` (one per list: ``early`` and
  ``late`` in the non-adaptive conditions; ``init``, ``random``,
  ``destabilize`` and ``stabilize`` in the adaptive condition), in lowercase
  and with consistent spelling.

Plotting
~~~~~~~~

- :func:`quail.plot` accepts a list of results (one row of panels) or a nested
  list (a grid of panels), with keyword arguments given per panel (#50, #51).
- ``plot_type='grid'`` draws one panel per subject (#43).
- ``plot_style='kde'`` draws kernel density curves (#45).
- ``listgroup=`` groups lists at plot time; ``xlabel=`` sets the label of the
  x axis; ``ncols=`` and ``figsize=`` set the layout of figures with several
  panels.
- Default figure sizes fit a notebook: 5 x 3.5 inches for a single plot
  (``figsize=`` now also works there), 3.4 x 2.8 inches per panel for a list
  of results and 1.9 x 1.6 inches per panel for ``plot_type='grid'``; axis
  labels are 12 points instead of 14.
- Plots for position-group accuracy, custom analyses, precision,
  distinctiveness, ``'irt'`` and ``'lagcrl'``.
- A keyword argument that neither seaborn nor matplotlib accepts raises a
  ``TypeError`` that names it (#84). seaborn's old ``ci=`` argument is
  translated to ``errorbar=`` with a ``DeprecationWarning``.

Loading and installing
~~~~~~~~~~~~~~~~~~~~~~

- :func:`quail.load` and :func:`quail.load_egg` read
  eggs and fried eggs saved by quail 0.2.x (HDF5 files) through h5py; deepdish
  is not needed (#128). See :doc:`tutorial/legacy_eggs`.
- Saved fried eggs (``.fegg``) hold plain arrays and lists, not a pickled
  pandas DataFrame, so a file written with one supported pandas version
  loads with any other. Files written the old way still load wherever
  pandas can read them.
- The optional packages (openai-whisper, sqlalchemy, h5py, hdf5plugin) are
  installed the first time a function needs them.
  :func:`quail.set_autoinstall` and the environment variables
  ``QUAIL_AUTO_INSTALL`` and ``SNOOZY_AUTO_INSTALL`` turn this off. See
  :doc:`tutorial/optional_dependencies`.
- New extras: ``legacy``, ``test`` and ``docs``.

Performance
~~~~~~~~~~~

- Permutation-corrected clustering and the reordering methods of
  :class:`quail.OptimalPresenter` are faster, and analyses no longer rebuild
  an egg for every list (#66, #96).

Fixed bugs
----------

- ``import quail`` failed on a clean installation because the ``six`` package
  was used without being a requirement.
- quail works with pandas 3 and current numpy, seaborn and SQLAlchemy.
- ``decode_speech(..., save=True)`` wrote an empty text file (#117).
- Quotes around words in transcript files are stripped when loading (#70).
- :meth:`quail.Egg.info` says "stimuli" instead of "words" (#105).
- ``quail.load('naturalistic')`` returned ``None``; ``quail.load`` now also
  accepts file names without the ``.egg`` or ``.fegg`` extension.
- Loading a fried egg with ``quail.load`` failed with the default arguments.
- ``analyze(..., listgroup=[1, 2])`` with one flat list of labels raised a
  ``TypeError``, and labels given as strings were split into characters.
- ``features='category'`` (one name as a string) was read as a list of
  characters.
- ``analyze('lagcrp', ts=...)`` raised an error.
- ``parallel=True`` needed the undeclared package ``pathos``; it now uses
  joblib.
- The fingerprint analysis with ``match='best'`` raised an error.
- Feature values of type ``numpy.float32`` raised a ``TypeError``.
- ``Fingerprint(init=egg)`` lost the feature names, so
  ``OptimalPresenter.order(method='stick')`` raised a ``KeyError``; the
  ``'best_stick'`` and ``'best_choice'`` methods raised a ``TypeError``.
- ``plot(subjconds=...)`` and ``plot(listconds=...)`` changed the data of the
  ``FriedEgg`` that was plotted.
- An unknown ``plot_type`` or ``plot_style`` raised an
  ``UnboundLocalError``; it now raises a ``ValueError`` listing the valid
  values.
- Titles and axis limits were applied to matplotlib's current axes instead
  of the axes passed as ``ax``.
- In a Jupyter session without ``%matplotlib inline``, only the first plot
  of the session was displayed when that plot was made by quail.
- ``match='best'`` raised a ``KeyError`` when a recalled item did not have
  the feature that items were compared on (for example a recalled word that
  was not presented, given without features). Such a recall is now not
  counted as a recall of any presented item.
- Lag-CRP plots show a legend, and their x axis spans the lags that have
  data instead of a fixed range of -5 to 5.

Removed
-------

- Support for Python older than 3.10.
- The ``six`` and ``future`` compatibility imports.
- Writing eggs as HDF5 files with deepdish. Eggs are saved with joblib; old
  files can still be read (see above).
- Distance functions given as strings of Python code (``'lambda a, b: ...'``).
  Pass the function itself.
- The sphinx-gallery example gallery in the documentation. The example scripts
  are listed on the :doc:`examples` page, and the tutorials are notebooks
  that are stored with their outputs.
- ``setup.py``; the package is described by ``pyproject.toml``.

Results that change
-------------------

The changes in this section alter the numbers or figures that the same call
produces. The values below were measured with quail 0.2.2 as released on PyPI
(Python 3.9, numpy 1.23) and with version 0.3.0, by the script
``scripts/compare_with_0_2_2.py`` in the repository. Each version loaded its
own copy of the example data; the presented items, the recalled items and
their feature values are the same in the two copies. Unless stated otherwise,
a value is for ``quail.load_example_data('automatic')`` analyzed with the
default arguments (one row per list) and then averaged over the 240 lists,
skipping ``NaN``. The ``manual`` example data hold the same presented and
recalled words as ``automatic``, in both versions, and give the same values.

quail 0.2.2 comes with the ``automatic``, ``manual`` and ``naturalistic``
example data only. Where a row names the Murdock subset, both versions
analyzed an egg made from the presented and recalled words of the first two
subjects of each of the six Murdock (1962) conditions of the dataset
``Murd62a`` hosted for ``quail.datasets`` (12 subjects, 960 lists of 10, 15, 20, 30 and 40 items,
one of them empty because a subject studied 79 lists). Rows named "one list" are for an egg with one
list of the eight items a to h and the recalls given in the row; x is a
response that is not on the list.

Lag-CRP: which transitions count
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In 0.2.2 a transition was counted in the numerator only if both recalls were
list items that had not been recalled before in that list, but the
denominator counted the possible lags from every recall of a list item: also
from the last recall of a list, from a recall followed by a response that was
not on the list, and from a repeated recall. Now a transition counts only if
both recalls are list items that were not recalled before in that list, in
the numerator and in the denominator alike.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - lag +1
     - 0.2222
     - 0.2630
   * - lag -1
     - 0.0956
     - 0.1100
   * - lag +1, Murdock subset
     - 0.2846
     - 0.4151
   * - lag +1, ``naturalistic``
     - 0.0820
     - 0.1385
   * - lag +1, one list, recalls a c d
     - 0.3333
     - 0.5
   * - lag +1, one list, recalls a x c d
     - 0.3333
     - 1
   * - lag +1, one list, recalls a b a c
     - 0.3333
     - 1

Lag-CRP: lags that were never possible are NaN
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In 0.2.2 a lag that no transition of a list could have had was given the
probability 0 for that list. Now it is ``NaN`` and is skipped when lists are
averaged. The columns for a lag of plus or minus the list length, which is
never possible, are always ``NaN``.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - lag -15
     - 0.0792 (240 lists)
     - 0.1939 (98 lists; ``NaN`` in 142)
   * - lag +15
     - 0.0167 (240 lists)
     - 0.0374 (107 lists; ``NaN`` in 133)
   * - lags -16 and +16
     - 0
     - NaN

(The values for lags -15 and +15 also reflect the change in which transitions
count.)

Accuracy: each list is divided by its own length
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In 0.2.2 the number of recalled items was divided by the width of the table
of presented items, which is the length of the longest list in the egg. Now
it is divided by the number of items presented in that list. Eggs whose lists
all have the same length are not affected: the accuracy, the serial position
curve and the probability of first recall of ``automatic`` are the same in
0.2.2 and 0.3.0 (accuracy 0.6073), and so are those of ``naturalistic``
(accuracy 0.3356).

In the serial position curve and the probability of first recall, a position
that a list does not have was 0 for that list in 0.2.2. Now it is ``NaN`` and
is skipped when lists are averaged. Positions that every list has are not
affected: positions 1 to 10 of the Murdock subset differ only because 0.2.2
also averages over the empty list (position 1: 0.4813 of 960 lists in 0.2.2,
0.4818 of 959 lists in 0.3.0).

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - accuracy, Murdock subset
     - 0.1865
     - 0.3910
   * - accuracy, one subject with a list of 4 items (2 recalled) and a list
       of 8 items (4 recalled)
     - 0.25 and 0.5
     - 0.5 and 0.5
   * - serial position curve, position 40, Murdock subset
     - 0.1615 (960 lists)
     - 0.9688 (the 160 lists of 40 items)

Items presented more than once in a list
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With exact matching, 0.2.2 took every recall of an item that was presented
more than once in its list as a recall of its first presentation. Now the
k-th recall of such an item is a recall of its k-th presentation, and a
further recall repeats the first. The values below are for one list of the
items a b c a e f g h (a at positions 1 and 4) with the recalls a b a.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - accuracy
     - 0.25
     - 0.375
   * - serial position curve, position 4
     - 0
     - 1

Clustering scores (``'temporal'`` and ``'fingerprint'``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The score of a transition says how close the item recalled next is to the
item just recalled, compared with the other items that could have been
recalled. Four things changed.

- The candidates. In 0.2.2 the item just recalled was itself a candidate (at
  distance 0 from itself), and an item recalled earlier stayed a candidate
  unless a transition out of it had been scored. Now the candidates are the
  presented items that have not been recalled yet, the item recalled next
  included. The :class:`quail.Fingerprint` and
  :class:`quail.OptimalPresenter` classes use the same candidates and the
  same score as the analyses.
- The score. It is now the percentile rank of Polyn, Norman & Kahana (2009,
  *Psychological Review*, 116(1), 129-156): the proportion of the other
  candidates that are farther from the item just recalled than the item
  recalled next, with candidates at the same distance counting one half,

  score = (G + (E - 1) / 2) / (n - 1),

  where G is the number of candidates farther away than the item recalled
  next, E the number at the same distance (that item included) and n the
  number of candidates. The closest candidate scores 1 and the farthest 0;
  when all the candidates are at the same distance (as for a feature that has
  the same value for every item, such as ``color`` and ``location`` in these
  data) the score is exactly 0.5. A transition with a single candidate left
  has no score and is left out of the average. This is the score that the
  psifr package computes (``1 - percentile_rank`` in ``psifr.stats``, as used
  by its ``rank_lags`` and ``rank_distance``). In 0.2.2 the score was the
  proportion of candidates farther away than the next item, plus half the
  proportion at the same distance (the next item included), so the farthest
  of n candidates scored 1/(2n) and the last item left 0.5.
- Lists with exactly two recalled list items, which have one transition, are
  now scored instead of being left out (if more than one candidate was left
  for that transition).
- A list whose observed score is ``NaN`` stays ``NaN`` with ``permute=True``
  instead of becoming 0.

Transitions to or from a response that was not on the list are skipped in
both versions.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - temporal clustering
     - 0.5395
     - 0.5993
   * - fingerprint: category
     - 0.5786
     - 0.6255
   * - fingerprint: size
     - 0.5444
     - 0.5748
   * - fingerprint: firstLetter
     - 0.4588
     - 0.5002
   * - fingerprint: wordLength
     - 0.4533
     - 0.4906
   * - fingerprint: color, and fingerprint: location
     - 0.5000
     - 0.5000
   * - temporal clustering, ``naturalistic`` (the egg of 0.2.2)
     - 0.7913
     - 0.7680
   * - fingerprint: topics, ``naturalistic`` (the egg of 0.2.2)
     - 0.7962
     - 0.7862
   * - temporal clustering, one list, recalls a c d
     - 0.7009
     - 0.8667
   * - temporal clustering, one list, recalls a x c d
     - 0.7500
     - 0.9000
   * - temporal clustering, one list, recalls a b a c
     - 0.8125
     - 1
   * - temporal clustering, one list, recalls a b
     - NaN
     - 1
   * - temporal clustering, one list, recall a, ``permute=True``,
       ``n_perms=10``
     - 0
     - NaN

In 0.2.2 the temporal clustering analysis raised ``KeyError: 'temporal'``
for an egg made from lists of words of unequal lengths, such as the
Murdock subset (0.3.0: 0.7264).

``match='best'``
~~~~~~~~~~~~~~~~

In 0.2.2 the recalled items of the ``naturalistic`` example data had a
``temporal`` feature equal to their output position, and ``match='best'``
with the default ``features`` compared recalled and presented items on
``topics`` and ``temporal`` together. In 0.3.0 the ``temporal`` values that
the recalled items have in that file are not used: a recalled item gets the
serial position of the presented item that it is. In 0.3.0 the default
``features`` and ``features=['topics']`` give the same values. With
``features=['topics']`` the accuracy, the serial position curve and the
probability of first recall are the same in the two versions.

The values below are for the ``naturalistic`` egg of 0.2.2 (see "Example
data" above) with ``match='best'`` and otherwise default arguments, averaged
over the 17 subjects.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - accuracy
     - 0.4533
     - 0.3356
   * - serial position curve, first position
     - 1.0000
     - 0.2353
   * - lag-CRP, lag +1
     - 0.9263
     - 0.1385
   * - accuracy, ``features=['topics']``
     - 0.3356
     - 0.3356
   * - lag-CRP, lag +1, ``features=['topics']``
     - 0.0820
     - 0.1385
   * - temporal clustering
     - ``KeyError: 'temporal'``
     - 0.7680
   * - fingerprint
     - ``KeyError: 'topics'``
     - topics 0.7862, temporal 0.7680

(The lag-CRP values with ``features=['topics']`` differ because of the change
in which transitions count.)

``match='smooth'``
~~~~~~~~~~~~~~~~~~

All results of ``match='smooth'`` change. In 0.2.2 the similarities of the
recalled items to the presented items (1 - distance) were used as they were
and averaged over the recalled items: they were not weights (the values of a
recalled item did not sum to 1, and could be negative), so the results were
not probabilities and did not correspond to a defined quantity. Now each
recalled item has weights over the presented items that are not negative and
sum to 1, and each analysis is the weighted version of the analysis with
exact matching (see ``match`` in :func:`quail.analyze`).

match='smooth': tau now defaults to None, meaning tau = 30 / (median
recalled-to-presented distance of each list, per feature), so results do not
depend on the feature's units. Pass a number to fix tau. tau with
similarity='correlation', 'cosine' or a function, or without match='smooth',
raises a ValueError.

The values below are for the ``naturalistic`` egg of 0.2.2 (see "Example
data" above) with ``match='smooth'`` and ``features=['topics']``, averaged
over the 17 subjects.

.. list-table::
   :header-rows: 1

   * - Value
     - 0.2.2
     - 0.3.0
   * - accuracy
     - 0.1614
     - 0.3517
   * - serial position curve, lowest and highest value
     - -0.0135, 0.2974
     - 0.0013, 0.8177
   * - probability of first recall, first position
     - 0.0596 (the same as the serial position curve)
     - 0.2241
   * - lag-CRP, lag -1 and lag +1
     - 0, 0
     - 0.0296, 0.1636
   * - accuracy, ``distance='correlation'``
     - 0.1095
     - 0.4360
   * - lag-CRP, lag +1, ``distance='correlation'``
     - 0
     - 0.0824
   * - fingerprint
     - 0
     - ``ValueError``

With the default arguments the distance of the ``topics`` feature of this
egg is the euclidean distance and the similarity is
``exp(-tau * distance)``, with tau scaled to each list's distances as
described above. :doc:`tutorial/naturalistic` shows other settings.

Precedence of grouping arguments and order of rows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``subjgroup``, ``listgroup``, ``subjname`` and ``listname`` passed to
:func:`quail.analyze` now take precedence over the ones stored in the egg;
before, the egg's values silently replaced the arguments. The rows of a
result are in order of first appearance of the group labels. The reason is
that an explicit argument is the more specific request.

``Fingerprint.update``
~~~~~~~~~~~~~~~~~~~~~~

The state of a :class:`quail.Fingerprint` after updates is now the mean of
the fingerprints it was initialized and updated with. Before, the running
average gave the earlier state too much weight.

Figures
~~~~~~~

- Error bars are reproducible. The bootstrapped confidence intervals of line
  and bar plots use ``seed=0`` unless a ``seed`` is passed; in 0.2.2 they
  differed from one call to the next. Measured on the serial position curve
  of two groups of lists (``listgroup=['early']*4 + ['late']*4``), drawn
  twice: the error bands of the two figures differ in 0.2.2 and are
  identical in 0.3.0.
- Default colors. With two or more groups, the colors are spread over the
  viridis palette; 0.2.2 did not set colors, so groups got the default
  colors of seaborn and matplotlib. For the two lines of the figure above:
  ``#1f77b4`` and ``#ff7f0e`` in 0.2.2 (with seaborn 0.13.2 and matplotlib
  3.9), ``#31688e`` and ``#35b779`` in 0.3.0.
- The x axis of lag-CRP plots spans all lags with data (see above), and
  positions and lags have whole-number ticks.
- quail no longer changes matplotlib's global color cycle when it draws a
  plot.
