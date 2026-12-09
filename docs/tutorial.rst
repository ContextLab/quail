.. _tutorial:

Tutorials
=========

The tutorials are Jupyter notebooks. They are in the ``docs/tutorial`` folder
of the `repository <https://github.com/ContextLab/quail>`_.

The basics
----------

.. toctree::
   :maxdepth: 1

   tutorial/egg
   tutorial/basic_analyze_and_plot
   tutorial/advanced_plotting
   tutorial/fingerprint

Analyses
--------

.. toctree::
   :maxdepth: 1

   tutorial/analysis_options
   tutorial/recall_timing
   tutorial/naturalistic
   tutorial/optimal_presenter

Plotting
--------

.. toctree::
   :maxdepth: 1

   tutorial/plotting_panels

Getting data in
---------------

.. toctree::
   :maxdepth: 1

   tutorial/speech_decoding
   tutorial/legacy_eggs
   tutorial/optional_dependencies

Example datasets
----------------

These tutorials load and analyze classic free recall datasets. The Murdock
(1962) and Polyn, Norman & Kahana (2009) data are downloaded with
:mod:`quail.datasets`; the Feature-Rich Free Recall data come with quail
(``quail.load_example_data('frfr')``).

.. toctree::
   :maxdepth: 1

   tutorial/murdock_1962
   tutorial/cmr_polyn_2009
   tutorial/frfr_heusser_2018
