XP epoch spectra
================

The :mod:`gaiaxpy.xp_epoch_spectra` subpackage provides tools for loading partially calibrated
Gaia XP epoch spectra, applying the internal instrument calibration, and fitting user-defined
source models.

The file-loading and calibration-library conversion helpers are also available directly from
:mod:`gaiaxpy` for convenience. For example::

   from gaiaxpy import load_epoch_spectra

   spectra_by_source = load_epoch_spectra("epoch_spectra.csv")

Classes used to construct and fit source models are available from the subpackage::

   from gaiaxpy.xp_epoch_spectra import BSplineBasis, LinearSourceModel, SourceUpdate

API
---

.. automodule:: gaiaxpy.xp_epoch_spectra
   :members: evaluate_aij, evaluate_design
   :undoc-members:
   :show-inheritance:

Bases
-----

.. automodule:: gaiaxpy.xp_epoch_spectra.bases
   :members:
   :undoc-members:
   :show-inheritance:

Calibration
-----------

.. automodule:: gaiaxpy.xp_epoch_spectra.calibration
   :members:
   :undoc-members:
   :show-inheritance:

Satellite metadata
------------------

.. automodule:: gaiaxpy.xp_epoch_spectra.satellite
   :members:
   :undoc-members:
   :show-inheritance:

Source models
-------------

.. automodule:: gaiaxpy.xp_epoch_spectra.source_model
   :members:
   :undoc-members:
   :show-inheritance:

Spectra
-------

.. automodule:: gaiaxpy.xp_epoch_spectra.spectra
   :members:
   :undoc-members:
   :show-inheritance:
