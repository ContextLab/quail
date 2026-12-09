.. _installation:

Installation
============

quail needs Python 3.10 or later. To install it, run:

.. code-block:: bash

    pip install quail

This installs quail with its core requirements:

+ numpy>=2.0.0
+ scipy>=1.10.0
+ matplotlib>=3.5.0
+ seaborn>=0.13.0
+ pandas>=2.2.2
+ joblib>=1.3.0
+ snoozy>=0.1.0

Example data
------------

Four example datasets (``automatic``, ``manual``, ``naturalistic`` and ``frfr``) are installed with quail and are loaded with
:func:`quail.load_example_data`. Further datasets are hosted in the Hugging
Face repository `contextlab/data <https://huggingface.co/datasets/contextlab/data>`_;
:func:`quail.datasets.load_dataset` downloads one the first time it is used
(with the Python standard library, so no extra package is needed), checks it
against a checksum shipped with quail and keeps it in a cache folder (set with
the environment variable ``QUAIL_DATA_DIR``). :func:`quail.datasets.list_datasets`
lists their names, and the :doc:`datasets` page describes them all.

Optional features
-----------------

Some features need further packages, which are grouped into "extras":

.. list-table::
   :header-rows: 1

   * - Extra
     - Packages
     - Needed for
   * - ``speech-decoding``
     - openai-whisper
     - :func:`quail.decode_speech`
   * - ``efficient-learning``
     - sqlalchemy
     - :func:`quail.loadEL`
   * - ``legacy``
     - h5py, hdf5plugin
     - loading eggs saved by quail 0.2.x
   * - ``docs``
     - sphinx, furo, nbsphinx, nbclient, nbformat, ipykernel
     - building this documentation
   * - ``test``
     - pytest, pytest-cov
     - running the tests

Extras are installed by naming them in square brackets:

.. code-block:: bash

    pip install "quail[speech-decoding]"
    pip install "quail[speech-decoding,efficient-learning]"

If a package of the first three extras is missing when a function first needs
it, quail installs it at that point. See :doc:`tutorial/optional_dependencies`
for details and for how to turn this off.

Speech decoding also needs `ffmpeg <https://ffmpeg.org/>`_, which pip cannot
install. Install it with your system's package manager, for example
``brew install ffmpeg`` or ``apt install ffmpeg``.

Installing from the repository
------------------------------

To install the development version:

.. code-block:: bash

    git clone https://github.com/ContextLab/quail.git
    cd quail
    pip install -e .

Running the tests and building the documentation
------------------------------------------------

.. code-block:: bash

    pip install -e ".[test]"
    pytest

    pip install -e ".[docs]"
    sphinx-build -W --keep-going -b html docs docs/_build/html

Building the documentation also needs `pandoc <https://pandoc.org/>`_.
