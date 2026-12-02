# GaiaXPy

GaiaXPy is a Python package for working with Gaia BP/RP (XP) spectra. It supports  DR3 and DR4 mean spectra and
provides tools for simulating DR4 XP coefficients and modelling DR4 epoch spectra.

| Task                                                                                   | GaiaXPy tools | Gaia releases |
|----------------------------------------------------------------------------------------| --- | --- |
| Sample continuous XP coefficients in pseudo-wavelength                                 | `convert` | DR3, DR4 |
| Reconstruct a flux spectrum on a wavelength grid in nm                                 | `calibrate` | DR3, DR4 |
| Compute synthetic photometry with magnitudes, fluxes and flux errors                   | `generate` | DR3, DR4 |
| Correct synthetic photometry flux errors where correction tables are available         | `generate` with `error_correction=True`, or `apply_error_correction` for existing photometry | DR3, DR4 |
| Simulate XP coefficients from spectra sampled in wavelength                            | `simulate` | DR4 |
| Load epoch spectra and build the matrices for predicting flux samples for each transit | `load_epoch_spectra`, `evaluate_aij`, `evaluate_design` | DR4 |

## Installation

To install the public release from PyPI:

```sh
pip install GaiaXPy
```

For a development or pre-release version, see the
[installation guide](https://gaiaxpy.readthedocs.io/en/latest/installation.html).

## Documentation and tutorials

- [GaiaXPy homepage and tutorials](https://gaia-dpci.github.io/GaiaXPy-website/)
- [GaiaXPy documentation](https://gaiaxpy.readthedocs.io/en/latest/)
- [Gaia Archive](https://archives.esac.esa.int/gaia/)

## Questions and feedback

For questions, bug reports or feature requests, use the
[GitHub issue tracker](https://github.com/gaia-dpci/GaiaXPy/issues). Bug reports
should include the GaiaXPy and Python versions, the function call, the complete
error message and a small example that reproduces the issue.

## Citation

Cite the DOI for the GaiaXPy version used in the analysis. See the
[citation guide](https://gaiaxpy.readthedocs.io/en/latest/cite.html) for
version-specific DOIs and references.

## Licence

[BSD 3-Clause](LICENCE).
