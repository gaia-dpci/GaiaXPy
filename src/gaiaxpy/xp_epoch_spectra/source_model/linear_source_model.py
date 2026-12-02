from __future__ import annotations

import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.source_model.base import SourceEpochData, SourceModel
from gaiaxpy.xp_epoch_spectra.source_model.basis import EpochBasis


class LinearSourceModel(SourceModel):
    """
    Source model defined as sum_k b_k Phi_k(pwl, epoch), for any user-supplied `EpochBasis`. The
    coefficients b_k are shared across all epochs; any time dependence must come from `bases`
    itself (e.g. via `ScaledBasis`/`ConcatenatedBasis`), so that fitting stays a single linear
    solve.

    A model with no time dependence can be constructed as
    `LinearSourceModel(ScaledBasis(bspline_bases))`.
    """

    def __init__(self, bases: EpochBasis, coefficients: np.ndarray | None = None):
        """
        Args:
            bases: basis functions Phi_k defining the model
            coefficients: fitted coefficients b_k, shape (bases.n_bases,). May be left unset
                until fitted by SourceUpdate.
        """
        self.bases = bases
        self.coefficients = coefficients

    @property
    def n_bases(self) -> int:
        return self.bases.n_bases

    def basis_values(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return self.bases.evaluate(pwl, epoch)

    def fit(self, source_data: SourceEpochData, weights: np.ndarray | None = None) -> None:
        """
        LSQ-fit `coefficients` with `numpy.linalg.lstsq`, a single, direct linear solve.
        """
        design_matrix = source_data.design_matrix
        target_flux = source_data.target_flux
        if weights is not None:
            design_matrix = design_matrix * weights[:, np.newaxis]
            target_flux = target_flux * weights

        coefficients, _residuals, _rank, _singular_values = np.linalg.lstsq(design_matrix, target_flux, rcond=None)
        self.coefficients = coefficients

    def apply(self, source_data: SourceEpochData) -> np.ndarray:
        if self.coefficients is None:
            raise ValueError('LinearSourceModel has not been fitted yet: coefficients is None.')
        return np.asarray(source_data.design_matrix @ self.coefficients)

    def sample(self, pwl: np.ndarray, epoch: EpochSpectrum | None = None) -> np.ndarray:
        if self.coefficients is None:
            raise ValueError('LinearSourceModel has not been fitted yet: coefficients is None.')
        return self.coefficients @ self.bases.evaluate(pwl, epoch)  # type: ignore[arg-type]
