from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum


@dataclass
class SourceEpochData:
    """
    Design matrix and bookkeeping produced by SourceUpdate.solve(), ready to be combined with a
    SourceModel's coefficients to predict partially-calibrated flux (SourceModel.apply()).

    `design_matrix` holds, for every sample of every epoch spectrum in the source update, the row
    sum_j a_ij * Phi_k,i+j: one row per sample, one column per basis function (see Section 3 and
    Eq. 2 of 'De Angeli, F., et al. (2026). Gaia Data Release 4: The BP/RP low-resolution spectral
    data'). `epoch_index` and `sample_index` relate each row back to the epoch spectrum and
    sample it was computed from. Rows for samples flagged as outliers (EpochSpectrum.outlier_mask)
    and epochs skipped by SourceUpdate (no matching calibration, or too few valid samples) are not
    included at all.

    Args:
        design_matrix: shape (n_rows, n_bases)
        target_flux: partially-calibrated flux each row should predict, shape (n_rows,)
        epoch_index: index into `epochs` of the epoch spectrum each row belongs to, shape
            (n_rows,)
        sample_index: index (within its own epoch spectrum's `pwl` array) of the sample each row
            belongs to, shape (n_rows,)
        epochs: epoch spectra that survived SourceUpdate's filtering (not necessarily the same
            as the original input list), indexed by `epoch_index`. Models whose parameters are tied to
            specific epochs (e.g. EpochScaledBasesModel's per-epoch scale factors) need this to relate
            `epoch_index` back to an actual EpochSpectrum.
    """
    design_matrix: np.ndarray
    target_flux: np.ndarray
    epoch_index: np.ndarray
    sample_index: np.ndarray
    epochs: list[EpochSpectrum]


class SourceModel(ABC):
    """
    Interface for a user-defined source model fitted to partially-calibrated epoch spectra.

    SourceUpdate propagates the model through the internal instrument calibration and fits it to
    the observed samples represented by a SourceEpochData design matrix.
    """

    @property
    @abstractmethod
    def n_bases(self) -> int:
        """
        Number of basis coefficients b_k defining this source model.
        """

    @abstractmethod
    def basis_values(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        """
        Evaluate this model's basis functions Phi_k at the given PWLs, for one epoch spectrum. Used
        by SourceUpdate to build the SourceEpochData design matrix (Eq. 1 of 'De Angeli, F., et al.
        (2026). Gaia Data Release 4: The BP/RP low-resolution spectral data').

        Args:
            pwl: pseudo-wavelength positions to evaluate the bases at, shape (n_positions,)
            epoch: epoch spectrum `pwl` was drawn from

        Returns:
            matrix Phi_k,i, shape (n_bases, n_positions)
        """

    @abstractmethod
    def fit(self, source_data: SourceEpochData, weights: np.ndarray | None = None) -> None:
        """
        Fit this model's parameters to a SourceEpochData design matrix, updating its internal state
        (e.g. coefficients) in place.

        Args:
            source_data: design matrix produced by SourceUpdate.solve()
            weights: optional per-row weight, shape (n_rows,), matching `source_data`'s rows.
                For inverse-variance weighting this is `1 / flux_error`, not `1 / flux_error**2` (the
                residual for each row is squared when forming the least-squares objective).
        """

    @abstractmethod
    def apply(self, source_data: SourceEpochData) -> np.ndarray:
        """
        Predict partially-calibrated flux for every row of a SourceEpochData design matrix.

        Args:
            source_data: design matrix produced by SourceUpdate.solve()

        Returns:
            predicted flux, shape (n_rows,), directly comparable to `source_data.target_flux`
        """

    @abstractmethod
    def sample(self, pwl: np.ndarray, epoch: EpochSpectrum | None = None) -> np.ndarray:
        """
        Evaluate the internally-calibrated spectrum on a user-defined array of PWLs.

        The returned flux is in the internally-calibrated system, not the partially-calibrated
        system of the input epoch spectra.

        Args:
            pwl: pseudo-wavelength positions to sample the spectrum at
            epoch: epoch spectrum to sample, for models whose bases depend on epoch covariates
                (e.g. observing time). Ignored by models with no such dependence.

        Returns:
            internally-calibrated flux at the given PWLs, shape matching `pwl`
        """
