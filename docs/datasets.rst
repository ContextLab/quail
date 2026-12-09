Datasets
========

quail comes with four example datasets, and :mod:`quail.datasets` downloads
more free recall datasets from the Hugging Face repository
`contextlab/data <https://huggingface.co/datasets/contextlab/data>`_. Every
dataset is a quail egg (see :doc:`tutorial/egg`).

Example data bundled with quail
-------------------------------

These eggs are installed with quail and are loaded with
:func:`quail.load_example_data`, with no download:

.. code-block:: python

    import quail
    egg = quail.load_example_data('automatic')

.. list-table::
   :header-rows: 1
   :widths: 15 35 50
   :class: datasets-table

   * - Name
     - Paper
     - What it holds
   * - ``automatic``
     - Ziman, Heusser, Fitzpatrick, Field & Manning (2018), *Behavior Research
       Methods*, https://doi.org/10.3758/s13428-018-1037-4
     - 30 subjects, 8 lists of 16 words each. The spoken recalls were
       transcribed automatically (speech-to-text). Items have the features
       ``category``, ``size``, ``firstLetter``, ``wordLength``, ``color`` and
       ``location``.
   * - ``manual``
     - Ziman et al. (2018), as above
     - The same experiment, with the spoken recalls transcribed by hand.
   * - ``naturalistic``
     - Heusser, Fitzpatrick & Manning (2021), *Nature Human Behaviour*,
       https://doi.org/10.1038/s41562-021-01051-6
     - 17 subjects watched an episode of *Sherlock* and recounted it. The
       video is 30 events and each recall 10 to 29 events, each a topic vector
       (feature ``topics``, compared by correlation); see
       :doc:`tutorial/naturalistic`.
   * - ``frfr``
     - Manning, Whitaker, Fitzpatrick, Lee, Frantz, Bollinger, Romanova, Field
       & Heusser (2023), *PsyArXiv*, https://doi.org/10.31234/osf.io/erzfp
     - 452 subjects in 11 conditions, 16 lists of 16 words each, with the
       word features of ``automatic``. ``egg.meta['condition']`` gives the
       condition of each subject and ``egg.meta['listgroup']`` a label for
       each list; see :doc:`tutorial/frfr_heusser_2018`.

Hosted datasets
---------------

There is one hosted dataset per study, named by the citation key of its paper
in the `Context Lab bibliography <https://github.com/ContextLab/CDL-bibliography>`_.
A study with several conditions is one egg: ``egg.meta['condition']`` gives
the condition of each subject where conditions varied between subjects, and
``egg.meta['listgroup']`` the condition of each list of each subject where
they varied within subjects. The table is made from the list of datasets that
ships with quail (``quail/data/datasets_index.json``).

.. hosted-datasets::

Loading a hosted dataset
------------------------

.. code-block:: python

    import quail
    quail.datasets.list_datasets()              # the names of the table above
    quail.datasets.dataset_info('Murd62a')      # citation, DOI, description, size
    egg = quail.datasets.load_dataset('Murd62a')

:func:`quail.datasets.load_dataset` downloads a dataset the first time it is
used (with the Python standard library: no extra package is needed) and keeps
it in a cache folder: the environment variable ``QUAIL_DATA_DIR``, otherwise
the platform cache folder (for example ``~/.cache/quail``). Later calls read
the cached file, also without a network connection. Every file, downloaded or
cached, is checked against the sha256 checksum in the list shipped with quail
before it is loaded, and a file that does not match is refused. The files come
from a fixed revision of the repository (``quail.datasets.REVISION``).

Grouping by condition
~~~~~~~~~~~~~~~~~~~~~

Pass the labels of the egg to the analyses: ``subjgroup`` averages the
subjects of each condition, and ``listgroup`` separates the lists of each
condition within each subject.

.. code-block:: python

    egg = quail.datasets.load_dataset('Murd62a')
    spc = egg.analyze('spc', subjgroup=egg.meta['condition'],
                      listgroup=['average'] * egg.n_lists)

    egg = quail.datasets.load_dataset('PolyEtal11')
    spc = egg.analyze('spc', listgroup=egg.meta['listgroup'])

``egg.meta`` also describes the source and the conversion of each dataset
(read ``egg.meta['conversion_notes']``), and ``egg.meta['lists']`` holds the
list-level fields of every list of every subject.

Sources
-------

The Penn datasets were compiled by Michael Kahana and the University of
Pennsylvania Computational Memory Lab. The datasets have been converted from
their public data archive.

If you use a dataset, please cite the paper listed for it.

The source archive does not state a license.

How the hosted files were made, and how to make them again byte for byte, is
described in
`scripts/penn/REPRODUCE.md <https://github.com/ContextLab/quail/blob/master/scripts/penn/REPRODUCE.md>`_.
