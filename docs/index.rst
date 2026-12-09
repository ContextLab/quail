**Quail**: A python toolbox for analyzing free recall experiments and plotting the results
====================================================================================================

.. image:: _static/murdock_1962_analysis.png
    :width: 100%
    :align: center
    :alt: Murdock (1962) Free Recall Analysis

`Quail <https://github.com/ContextLab/quail>`_ is a library for analyzing and visualizing free recall data
in Python. It is built on top of matplotlib and seaborn.  For sample Jupyter
notebooks, click `Examples <https://github.com/ContextLab/quail-example-notebooks>`_
and to read the paper, click
`Paper <https://joss.theoj.org/papers/10.21105/joss.00424>`_.

Some key features of Quail are:

+ A simple data structure for encoding and recall data (eggs).
+ A set of functions for analyzing data: accuracy, serial position curves, probability of first (and Nth) recall, lag-CRP, memory fingerprints, inter-response times, and precision and distinctiveness for naturalistic recall.
+ Plotting functions for every analysis, with options for grouping, styles and multi-panel figures.
+ Tools for loading data and for transcribing audio recordings of recall with OpenAI Whisper, including word timings.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   tutorial
   examples
   api
   whats_new
