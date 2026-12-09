.. _whats_new:

What's new in 0.3.0
===================

This page lists the changes between quail 0.2.2 and quail 0.3.0. Numbers in
parentheses are issue numbers in the
`issue tracker <https://github.com/ContextLab/quail/issues>`_.

New features
------------

Recall timing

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
  ``exp(-tau * distance)``; default 1.0). The other analyses raise a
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

Plotting

- :func:`quail.plot` accepts a list of results (one row of panels) or a nested
  list (a grid of panels), with keyword arguments given per panel (#50, #51).
- ``plot_type='grid'`` draws one panel per subject (#43).
- ``plot_style='kde'`` draws kernel density curves (#45).
- ``listgroup=`` groups lists at plot time; ``xlabel=`` sets the label of the
  x axis; ``ncols=`` and ``figsize=`` set the layout of figures with several
  panels.
- Plots for position-group accuracy, custom analyses, precision,
  distinctiveness, ``'irt'`` and ``'lagcrl'``.
- A keyword argument that neither seaborn nor matplotlib accepts raises a
  ``TypeError`` that names it (#84). seaborn's old ``ci=`` argument is
  translated to ``errorbar=`` with a ``DeprecationWarning``.

Loading and installing

- :func:`quail.load`, :func:`quail.load_egg` and ``quail.load.load_fegg`` read
  eggs and fried eggs saved by quail 0.2.x (HDF5 files) through h5py; deepdish
  is not needed (#128). See :doc:`tutorial/legacy_eggs`.
- The optional packages (openai-whisper, sqlalchemy, h5py, hdf5plugin) are
  installed the first time a function needs them.
  :func:`quail.set_autoinstall` and the environment variables
  ``QUAIL_AUTO_INSTALL`` and ``SNOOZY_AUTO_INSTALL`` turn this off. See
  :doc:`tutorial/optional_dependencies`.
- New extras: ``legacy``, ``test`` and ``docs``.

Performance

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
- ``load_fegg`` failed with its default arguments.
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
produces. The values below were computed with the code before these changes
(the ``master`` branch at commit 1bca992) and with version 0.3.0, on the example data
that come with quail. Unless stated otherwise they are for
``quail.load_example_data('automatic')`` analyzed with
``listgroup=['average']*8`` and then averaged over the 30 subjects.

Lag-CRP: which transitions count
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before, responses that were not on the list were removed before lags were
computed, so that the two list items on either side of such a response were
counted as one transition; and a repeated recall was counted as a transition
without the corresponding opportunity being counted. Now a transition counts
only if both recalls are list items that were not recalled before in that
list, in the numerator and in the denominator alike. The reason is that the
old counts mixed transitions that did happen with ones that did not, and
included divisions by zero whose result was replaced by 0.

.. list-table::
   :header-rows: 1

   * - Value
     - Before
     - 0.3.0
   * - lag +1
     - 0.2496
     - 0.2630
   * - lag -1
     - 0.1135
     - 0.1095
   * - lag +1, ``murd62``, first 3 subjects, all 80 lists averaged
     - 0.3681
     - 0.4568

Lag-CRP: lags that were never possible are NaN
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before, a lag that no transition of a list could have had was given the
probability 0 for that list. Now it is ``NaN`` and is skipped when lists are
averaged. The reason is that a 0 for an impossible lag pulls the average for
large lags toward 0. The columns for a lag of plus or minus the list length,
which is never possible, are always ``NaN``.

.. list-table::
   :header-rows: 1

   * - Value
     - Before
     - 0.3.0
   * - lag -15
     - 0.0896
     - 0.2639
   * - lag +15
     - 0.0208
     - 0.0489
   * - lags -16 and +16
     - 0
     - NaN

(The values for lags -15 and +15 also reflect the change in which transitions
count.)

Accuracy: each list is divided by its own length
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before, the number of recalled items was divided by the width of the table of
presented items, which is the length of the longest list in the egg. Now it is
divided by the number of items presented in that list. The reason is that
accuracy was too low for every list shorter than the longest one. Eggs whose
lists all have the same length are not affected (``automatic``: 0.6073 before
and after).

.. list-table::
   :header-rows: 1

   * - Value
     - Before
     - 0.3.0
   * - accuracy, ``murd62``, first 3 subjects (lists of 10 items in an egg
       that is 40 items wide), all 80 lists averaged
     - 0.1692
     - 0.6767

The new value equals the mean of the serial position curve over the 10
positions (0.6767).

Clustering scores (``'temporal'`` and ``'fingerprint'``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Three things changed. Lists with exactly two recalled list items, which have
one transition, are now scored instead of being left out. Transitions to or
from a response that was not on the list are skipped; before, such responses
were removed first, which joined the items on either side of them into a
transition that did not happen. And a list whose observed score is ``NaN``
stays ``NaN`` with ``permute=True`` instead of becoming 0. The reason in each
case is that the score should describe the transitions that the subject made.

.. list-table::
   :header-rows: 1

   * - Value
     - Before
     - 0.3.0
   * - temporal clustering
     - 0.6333
     - 0.6393
   * - fingerprint: category
     - 0.6610
     - 0.6627
   * - fingerprint: size
     - 0.6188
     - 0.6169
   * - fingerprint: firstLetter
     - 0.5508
     - 0.5498
   * - fingerprint: wordLength
     - 0.5426
     - 0.5415

In addition, the fingerprint analysis with ``match='best'`` uses the same
rank-based score as ``match='exact'`` (it raised an error before), and with
``match='smooth'`` it raises a ``ValueError``.

``match='smooth'``
~~~~~~~~~~~~~~~~~~

All results of ``match='smooth'`` change. Before, the similarities of the
recalled items to the presented items (1 - distance) were used as they were
and averaged over the recalled items: they were not weights (the values of a
recalled item did not sum to 1, and could be negative), so the results were
not probabilities and did not correspond to a defined quantity. Now each
recalled item has weights over the presented items that are not negative and
sum to 1, and each analysis is the weighted version of the analysis with
exact matching (see ``match`` in :func:`quail.analyze`).

The values below are for ``quail.load_example_data('naturalistic')`` with
``features=['topics']``, averaged over the 17 subjects. The "before" column
was computed with the last commit before this change (10d594b), not with the
``master`` branch.

.. list-table::
   :header-rows: 1

   * - Value
     - Before
     - 0.3.0
   * - accuracy
     - 0.1614
     - 0.4533
   * - serial position curve, lowest and highest value
     - -0.0135, 0.2974
     - 0.3816, 0.5170
   * - lag-CRP, lag -1 and lag +1
     - 0, 0
     - 0.0371, 0.0371
   * - accuracy, ``distance='correlation'``
     - 0.1095
     - 0.4360
   * - lag-CRP, lag +1, ``distance='correlation'``
     - 0
     - 0.0824

With the default arguments the distance of the ``topics`` feature of this
data set is the euclidean distance, the similarity is
``exp(-1.0 * distance)``, and the weights of a recalled item are nearly the
same for all presented items, so the curves are nearly flat.
:doc:`tutorial/naturalistic` shows other settings.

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
  and bar plots use ``seed=0`` unless a ``seed`` is passed; before, they
  differed slightly from one call to the next. The reason is that the same
  data should give the same figure.
- Default colors. With two or more groups, the colors are spread over the
  whole viridis palette; before, neighboring groups got neighboring, similar
  colors. The reason is that the groups are easier to tell apart.
- The x axis of lag-CRP plots spans all lags with data (see above), and
  positions and lags have whole-number ticks.
- quail no longer changes matplotlib's global color cycle when it draws a
  plot.
