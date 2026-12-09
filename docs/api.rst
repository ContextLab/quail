.. _api_ref:

API reference
=============

.. currentmodule:: quail

Data objects
------------

.. autoclass:: quail.Egg
   :members:

.. autoclass:: quail.FriedEgg
   :members:

Analysis
--------

.. autofunction:: quail.analyze

Plotting
--------

.. autofunction:: quail.plot

Loading and saving
------------------

Eggs and fried eggs are saved with :meth:`quail.Egg.save` and
:meth:`quail.FriedEgg.save`.

.. autofunction:: quail.load

.. autofunction:: quail.load_egg

.. autofunction:: quail.load_fegg

.. autofunction:: quail.load_example_data

.. autofunction:: quail.load_transcript

.. autofunction:: quail.loadEL

Hosted datasets
---------------

.. automodule:: quail.datasets
   :members: list_datasets, dataset_info, load_dataset, fetch, data_dir

.. currentmodule:: quail

Working with eggs
-----------------

.. autofunction:: quail.stack_eggs

.. autofunction:: quail.crack_egg

.. autofunction:: quail.recmat2egg

.. autofunction:: quail.df2list

Speech decoding
---------------

.. autofunction:: quail.decode_speech

Fingerprints and adaptive list ordering
---------------------------------------

.. autoclass:: quail.Fingerprint
   :members:

.. autoclass:: quail.OptimalPresenter
   :members:

Distance functions
------------------

These are defined in ``quail.distance`` and are also available as
``quail.<name>``.

.. autofunction:: quail.get_distance

.. autofunction:: quail.feature_distances

.. autofunction:: quail.match

.. autofunction:: quail.euclidean

.. autofunction:: quail.correlation

.. py:data:: quail.dist_funcs

   Dictionary that maps the names of quail's own distance functions
   (``'match'``, ``'euclidean'`` and ``'correlation'``) to the functions.

Optional dependencies
---------------------

.. py:function:: quail.set_autoinstall(enabled=True)

   Turns the installation of missing optional packages on first use on or off
   (see :doc:`tutorial/optional_dependencies`).

   Called as a statement, it changes the setting until the next call. Used in
   a ``with`` statement, it changes the setting for that block only. With
   ``enabled=False``, a missing optional package raises an ``ImportError``
   whose message names the ``pip install "quail[<extra>]"`` command to run.
   The environment variable ``QUAIL_AUTO_INSTALL=0`` has the same effect and
   is overridden by a call to this function; ``SNOOZY_AUTO_INSTALL=0`` turns
   installation off and cannot be overridden by it.

   :param bool enabled: ``True`` allows installation, ``False`` does not.
   :returns: the setting, usable as a context manager; its ``enabled``
       attribute is the value.
   :raises TypeError: if ``enabled`` is not ``True`` or ``False``.

Eggs saved by quail 0.2.x
-------------------------

:func:`quail.load`, :func:`quail.load_egg` and :func:`quail.load_fegg`
call these functions when a file is in the old format.

.. automodule:: quail.legacy
   :members: is_legacy_egg, load_legacy_egg, load_legacy_fegg, read_legacy_file
