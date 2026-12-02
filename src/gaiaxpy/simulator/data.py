"""Prepare photon-flux spectra and hold intermediate simulator results."""
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from gaiaxpy.core.nature import HC
from gaiaxpy.simulator.util.flux_rebinner import FluxRebinner
from gaiaxpy.spectrum.spectral_energy_distribution import SpectralEnergyDistribution


@dataclass(eq=False)
class InputSpectrum:
    """Hold one source's photon flux on an instrument wavelength grid.

    Attributes:
        source_id (int): Identifier retained from the input table.
        photon_flux (numpy.ndarray): One-dimensional, rebinned photon-flux
            density in photons s^-1 nm^-1 m^-2.
    """
    source_id: int
    photon_flux: np.ndarray


@dataclass(eq=False)
class SimulatedSpectrum:
    """Hold ensemble statistics for one source and photometer.

    Attributes:
        source_id (int): Identifier retained from the input table.
        coefficients (numpy.ndarray): One-dimensional mean coefficient vector.
        covariance (numpy.ndarray): Square sample covariance matrix of the
            ensemble's coefficient vectors, before the output correction.
    """
    source_id: int
    coefficients: np.ndarray
    covariance: np.ndarray


def iter_photon_spectra(spectra: list[SpectralEnergyDistribution],
                        instrument_sampling: np.ndarray) -> Iterator[InputSpectrum]:
    """Convert and rebin each input spectrum in table order.

    Args:
        spectra (list[SpectralEnergyDistribution]): Input spectra in source order.
        instrument_sampling (numpy.ndarray): Increasing output bin centres in
            nm, with at least two positions.

    Yields:
        InputSpectrum: Source ID and photon-flux density averaged over the
        instrument bins. Conversion uses flux * sampling / hc, with the
        simulator's existing hc value in J nm. Input flux arrays are unchanged.
    """
    rebinner = FluxRebinner(instrument_sampling)
    for spectrum in spectra:
        sampling = spectrum.get_positions()
        photon_flux = (spectrum.flux * sampling) / HC
        yield InputSpectrum(spectrum.get_source_id(), rebinner(sampling, photon_flux))
