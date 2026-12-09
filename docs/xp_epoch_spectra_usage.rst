Using XP epoch spectra
======================

GaiaXPy provides tools for comparing models with partially calibrated Gaia DR4
XP epoch spectra. A typical workflow is to load the instrument calibrations,
evaluate the instrument-response and XP design matrices for each observation,
and use them to predict observed fluxes from model coefficients.

For example, a variable-star analysis can fit some parameters across all epochs
and allow others to vary between observations. The model and fitting method are
chosen by the analysis.

.. warning::

    **Working with XP epoch spectra requires an external instrument calibration
    library**, which is **not** distributed with GaiaXPy. This file is required to
    evaluate the instrument-response matrices, but not to load the epoch spectra.

    See the :doc:`FAQs <faqs>` for information on how to obtain the calibration
    library, and the
    `epoch spectra tutorial <https://gaia-dpci.github.io/GaiaXPy-website/tutorials/current/epoch-spectra-tutorial.html>`_
    for an example of how to download it programmatically.

    Once the calibration file has been obtained, it can be loaded as follows:

    .. code-block:: python

        from gaiaxpy.xp_epoch_spectra import load_calibration_libraries

        calibrations = load_calibration_libraries('path/to/calibrations.h5')

Inputs
------

``load_epoch_spectra`` and ``evaluate_aij`` accept:

* Local ``CSV``, ``ECSV``, ``FITS``, ``XML/VOTable`` (plain or binary), or ``Parquet`` files,
  supplied as ``str`` or ``pathlib.Path``. This includes ``.gz`` and ``.zip`` files as provided
  by the `Gaia Archive <https://archives.esac.esa.int/gaia/>`_.
* pandas DataFrames containing Archive-format ``EPOCH_SPECTRUM_XP`` columns.
* A single integer source ID, or a list or tuple of source IDs (not transit IDs).
* An ADQL query returning a ``source_id`` column.

These functions work with DR4 epoch spectra, rather than mean-spectrum
coefficients. Source-ID selections and queries retrieve the required data from
the Archive. Lists and tuples accept integers, integer strings, or a mixture.

Archive access is anonymous by default. To sign in, pass ``username`` and
``password``, or pass ``credentials_file`` with the username and password on
separate lines. Do not combine these options. Using ``credentials_file`` is recommended.

Loading spectra and calibrations
--------------------------------

``load_epoch_spectra`` returns BP and RP ``EpochSpectrum`` objects grouped by
integer source ID. Its ``source_ids`` argument filters the loaded sources;
it does not request additional data.

.. code-block:: python

    from gaiaxpy.xp_epoch_spectra import load_epoch_spectra

    by_source = load_epoch_spectra('EPOCH_SPECTRUM_XP.ecsv.gz')

Loading spectra alone does not require instrument calibrations. To evaluate
matrices or fit a source model, load the corresponding HDF5 calibration file:

.. code-block:: python

    from gaiaxpy.xp_epoch_spectra import load_calibration_libraries

    calibrations = load_calibration_libraries('calibrations.h5')


Predicting observed epoch fluxes
--------------------------------

``evaluate_aij`` selects the calibration for each transit and calculates its
BP and RP instrument-response matrices. Use ``full=True`` to retain the observed
fluxes, flux errors, observation times and other input columns. Then use
``evaluate_design`` to evaluate the XP basis on each matrix's pseudo-wavelength
neighbourhood:

.. code-block:: python

    from gaiaxpy.xp_epoch_spectra import evaluate_aij, evaluate_design

    epochs = evaluate_aij('EPOCH_SPECTRUM_XP.ecsv.gz', calibrations, full=True)
    epochs = evaluate_design(epochs)

``evaluate_aij`` also accepts ``by_source`` from the spectrum loader. Its output
has one row per transit, with source/transit identifiers, ``bp_a_ij``,
``rp_a_ij``, ``bp_pwl_neighbour`` and ``rp_pwl_neighbour``. ``evaluate_design``
adds ``bp_design`` and ``rp_design`` to a copy of that table.

For each epoch and photometer, ``a_ij @ design @ coefficients`` predicts the
observed flux samples. The model coefficients must use the same XP basis and
ordering as the design matrix. Compare these predictions with the measured
fluxes and flux errors using your chosen fitting method. GaiaXPy supplies the
matrices; stellar-model grids, parameter constraints and optimisation are part
of the analysis. Both functions return DataFrames with configuration metadata
in ``attrs['gaiaxpy_metadata']``.

Missing data and fitting
------------------------

Missing photometers have no ``EpochSpectrum`` object and appear as ``None`` in
the matrix columns. By default, transits with neither photometer are retained;
``load_epoch_spectra(..., remove_missing=True)`` omits them. Some non-nominal
observations also have no matrix unless ``recover_non_nominal=True`` explicitly
requests an alternative calibration; other missing calibrations raise an error.

GaiaXPy also provides ``LinearSourceModel``, ``EpochScaledBasesModel`` and
``SourceUpdate`` for fitting source models built from basis functions. See the
:doc:`API reference <gaiaxpy.xp_epoch_spectra>` for details of these classes and
the functions above. See also the
`GaiaXPy tutorials <https://gaia-dpci.github.io/GaiaXPy-website/tutorials.html>`_.
