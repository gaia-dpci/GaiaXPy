"""Spectral energy distributions sampled in wavelength."""

import numpy as np

from .sampled_spectrum import SampledSpectrum


class SpectralEnergyDistribution(SampledSpectrum):
    """Hold one source's energy-flux density on a validated wavelength grid."""

    def __init__(self, source_id, wavelength: np.ndarray, flux: np.ndarray):
        """Store wavelengths in nm and flux in W nm^-1 m^-2.

        The caller validates the shared wavelength grid. Each spectrum requires
        one real-valued flux sample per wavelength.
        """
        super().__init__(source_id, wavelength)
        if not isinstance(flux, np.ndarray) or flux.ndim != 1 or flux.dtype.kind not in 'iuf':
            raise ValueError(f'Flux for source_id {source_id} must be a one-dimensional array of real numbers.')
        if flux.size != self.n_samples:
            raise ValueError(f'Flux for source_id {source_id} must have {self.n_samples} samples '
                             f'to match sampling, got {flux.size}.')
        self.pos = wavelength
        self.flux = flux
