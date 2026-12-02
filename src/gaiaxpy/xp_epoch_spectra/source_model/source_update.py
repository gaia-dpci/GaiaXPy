from __future__ import annotations

import logging

import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.calibration.calibration_library import CalibrationSource
from gaiaxpy.xp_epoch_spectra.forward_model.aij import _evaluate_epoch_aij
from gaiaxpy.xp_epoch_spectra.satellite import XpType
from gaiaxpy.xp_epoch_spectra.source_model.base import SourceEpochData, SourceModel

logger = logging.getLogger(__name__)


class SourceUpdate:
    """
    Fit a SourceModel to a list of partially-calibrated epoch spectra.

    For each epoch spectrum, the source model is propagated through the applicable internal
    instrument calibration to predict the observed sample fluxes. This is the forward-modelling
    approach described by De Angeli et al. (2026), Section 3.3 and Equation (1).
    """

    def __init__(self, epoch_spectra: list[EpochSpectrum], model: SourceModel,
                 calibrations: dict[XpType, CalibrationSource], min_samples_per_epoch: int = 1,
                 min_num_epochs: int = 1):
        """
        Args:
            epoch_spectra: partially-calibrated epoch spectra to fit the model to
            model: source model to fit
            calibrations: instrument calibration source per photometer (a CalibrationLibrary or
                LazyCalibrationLibrary), used to select the correct calibration for each epoch spectrum
            min_samples_per_epoch: an epoch spectrum is dropped from the fit if fewer than this
                many of its samples remain after excluding outliers (EpochSpectrum.outlier_mask), or if
                no matching instrument calibration can be found for it (logged either way)
            min_num_epochs: `solve()` raises ValueError if fewer than this many epochs remain
                after filtering
        """
        self.epoch_spectra = epoch_spectra
        self.model = model
        self.calibrations = calibrations
        self.min_samples_per_epoch = min_samples_per_epoch
        self.min_num_epochs = min_num_epochs
        self._source_data: SourceEpochData | None = None

    def solve(self, weighted: bool = True) -> SourceEpochData:
        """
        Evaluate the model's basis functions at all the PWL values required to reproduce every
        epoch spectrum, convolve them with each epoch spectrum's instrument calibration
        (CalibrationLibrary.get_calibration_for_epoch_spectrum and InstrumentModel.evaluate), and
        fit the model's parameters to the partially-calibrated flux (Eq. 1 of 'De Angeli, F., et al.
        (2026). Gaia Data Release 4: The BP/RP low-resolution spectral data') via `self.model.fit(...)`.

        Args:
            weighted: if True (the default), weight each sample's residual by
                `1 / flux_error` (inverse-variance weighted least squares); if False, every sample is
                weighted equally

        Returns:
            the resulting SourceEpochData design matrix, also cached and retrievable via
            `get_source_data()`
        """
        source_data, flux_error = self._build_source_data()
        weights = 1.0 / flux_error if weighted else None
        self.model.fit(source_data, weights=weights)
        self._source_data = source_data
        return source_data

    def get_source_data(self) -> SourceEpochData | None:
        """
        Retrieve the SourceEpochData computed by the last call to `solve()`.

        Returns:
            cached SourceEpochData, or None if `solve()` has not been called yet
        """
        return self._source_data

    def _build_source_data(self) -> tuple[SourceEpochData, np.ndarray]:
        design_rows: list[np.ndarray] = []
        target_flux: list[np.ndarray] = []
        flux_error: list[np.ndarray] = []
        epoch_index: list[np.ndarray] = []
        sample_index: list[np.ndarray] = []
        surviving_epochs: list[EpochSpectrum] = []

        for epoch in self.epoch_spectra:
            library = self.calibrations.get(epoch.xp)
            if library is None:
                logger.warning('No calibration source provided for photometer %s: transit %d not added.', epoch.xp,
                               epoch.transit_id)
                continue

            calibration = library.get_calibration_for_epoch_spectrum(epoch)
            if calibration is None:
                logger.warning('No matching instrument calibration for transit %d (%s): not added.', epoch.transit_id,
                               epoch.xp)
                continue

            valid = ~epoch.outlier_mask
            n_valid = int(np.count_nonzero(valid))
            if n_valid < self.min_samples_per_epoch:
                logger.warning(
                    'Transit %d has too few samples after masking (%d < min_samples_per_epoch=%d): not added.',
                    epoch.transit_id,
                    n_valid,
                    self.min_samples_per_epoch,
                )
                continue

            a, all_neighbour_pwls = _evaluate_epoch_aij(epoch, library, calibration)
            basis_values = self.model.basis_values(all_neighbour_pwls, epoch)  # (n_bases, n_cols)
            rows = a @ basis_values.T  # (n_samples, n_bases)

            epoch_position = len(surviving_epochs)
            valid_sample_indices = np.nonzero(valid)[0]

            design_rows.append(rows[valid])
            target_flux.append(epoch.flux[valid])
            flux_error.append(epoch.flux_error[valid])
            epoch_index.append(np.full(valid_sample_indices.shape, epoch_position))
            sample_index.append(valid_sample_indices)
            surviving_epochs.append(epoch)

        if len(surviving_epochs) < self.min_num_epochs:
            raise ValueError(
                f'Only {len(surviving_epochs)} epoch(s) survived filtering, fewer than '
                f'min_num_epochs={self.min_num_epochs}.'
            )

        source_data = SourceEpochData(
            design_matrix=np.concatenate(design_rows, axis=0),
            target_flux=np.concatenate(target_flux, axis=0),
            epoch_index=np.concatenate(epoch_index, axis=0),
            sample_index=np.concatenate(sample_index, axis=0),
            epochs=surviving_epochs
        )
        return source_data, np.concatenate(flux_error, axis=0)
