Index
=====

|License|

.. |License| image:: https://img.shields.io/badge/License-BSD_3--Clause-blue.svg
   :target: https://opensource.org/licenses/BSD-3-Clause

GaiaXPy is a Python library to facilitate handling Gaia BP/RP spectra as distributed from the `Gaia Archive <https://gea.esac.esa.int/archive/>`_.

Package overview
================
.. list-table::
   :widths: auto
   :header-rows: 1

   * - Subpackage
     - Description
   * - Calibrator
     - Implementation of the calibrator tool.
   * - Cholesky
     - Subpackage that implements the Cholesky functionality (inverse covariance, etc.).
   * - Converter
     - Implementation of the converter tool.
   * - Core
     - Constants and internal generic functions.
   * - Generator
     - Subpackage to generate synthetic photometry
   * - Input reader
     - Read files, DataFrames and Archive selections.
   * - Output
     - Save results and read their metadata.
   * - Photometric system
     - Discover and select built-in and additional photometric filters.
   * - Plotter
     - Subpackage to plot the output of some of the tools.
   * - Simulator
     - Simulate DR4 XP coefficients from sampled flux spectra.
   * - Spectrum
     - Implementation of different types of spectra.
   * - XP epoch spectra
     - Tools for loading and fitting partially calibrated Gaia XP epoch spectra.

Contents
========

.. toctree::
   :maxdepth: 3

   Homepage <https://gaia-dpci.github.io/GaiaXPy-website/>
   description
   installation
   usage
   xp_epoch_spectra_usage
   Tutorials <https://gaia-dpci.github.io/GaiaXPy-website/tutorials.html>
   faqs
   support
   caveats
   gaiaxpy
   links
   cite
   releasenotes
