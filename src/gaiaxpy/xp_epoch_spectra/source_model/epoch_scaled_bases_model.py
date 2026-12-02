from __future__ import annotations

import numpy as np
import scipy.optimize

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.source_model.base import SourceEpochData, SourceModel
from gaiaxpy.xp_epoch_spectra.source_model.basis import EpochBasis


class EpochScaledBasesModel(SourceModel):
    """
    Source model defined as g_t * sum_k b_k Phi_k(pwl, epoch), where the basis coefficients b_k are
    shared across all epochs but an additional per-epoch scale factor g_t is *itself an unknown*,
    fitted jointly with b_k. Suited to sources whose spectral energy distribution does not vary
    across the XP wavelength range, except for an overall flux scale that can vary per epoch in a
    way that isn't known in advance.

    Unlike LinearSourceModel, g_t being a free parameter makes this a bilinear fit (product of two
    sets of unknowns, b_k and g_t). The fit contains K shared basis coefficients and T per-epoch
    scale factors. `fit` uses `scipy.optimize.least_squares` (method='trf', with an analytic
    Jacobian and g_t >= 0 bounds) to solve all K+T parameters jointly, rather than a single
    `lstsq()` call like LinearSourceModel.

    Note the fitted `scales`/`coefficients` have a scale ambiguity: `(g_t, b_k)` and `(c*g_t,
    b_k/c)` predict identical flux for any `c != 0`, so individual g_t/b_k values are only defined
    up to a common scale factor (only their product, i.e. the predicted spectrum, is identifiable).
    """

    def __init__(self, bases: EpochBasis, n_epochs: int | None = None, coefficients: np.ndarray | None = None,
                 scales: np.ndarray | None = None):
        """
        Args:
            bases: basis functions Phi_k defining the shared part of the model
            n_epochs: number of epochs T, i.e. number of independent scale factors g_t. May be
                left unset until fitted by SourceUpdate, which determines it from the data; if set here,
                SourceUpdate.solve() will raise if it doesn't match the actual number of fitted epochs.
            coefficients: fitted shared coefficients b_k, shape (bases.n_bases,). May be left
                unset until fitted by SourceUpdate.
            scales: fitted per-epoch scale factors g_t, shape (n_epochs,). May be left unset
                until fitted by SourceUpdate.
        """
        self.bases = bases
        self.n_epochs = n_epochs
        self.coefficients = coefficients
        self.scales = scales
        self.epochs: list[EpochSpectrum] | None = None

    @property
    def n_bases(self) -> int:
        return self.bases.n_bases

    def basis_values(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return self.bases.evaluate(pwl, epoch)

    def fit(self, source_data: SourceEpochData, weights: np.ndarray | None = None) -> None:
        """
        Jointly fit `scales` (g_t) and `coefficients` (b_k) with `scipy.optimize.least_squares`.
        """
        design_matrix = source_data.design_matrix
        target_flux = source_data.target_flux
        epoch_index = source_data.epoch_index
        n_epochs = len(source_data.epochs)

        if self.n_epochs is not None and self.n_epochs != n_epochs:
            raise ValueError(f'n_epochs={self.n_epochs} does not match the {n_epochs} epoch(s) present in source_data')

        n_bases = self.n_bases
        row_weights = weights if weights is not None else np.ones(len(target_flux))

        def residuals(x: np.ndarray) -> np.ndarray:
            scales, coefficients = x[:n_epochs], x[n_epochs:]
            predicted = scales[epoch_index] * (design_matrix @ coefficients)
            return np.asarray(row_weights * (predicted - target_flux))

        def jacobian(x: np.ndarray) -> np.ndarray:
            scales, coefficients = x[:n_epochs], x[n_epochs:]
            design_dot_coefficients = design_matrix @ coefficients
            jac = np.zeros((len(target_flux), n_epochs + n_bases))
            jac[np.arange(len(target_flux)), epoch_index] = row_weights * design_dot_coefficients
            jac[:, n_epochs:] = row_weights[:, np.newaxis] * scales[epoch_index, np.newaxis] * design_matrix
            return jac

        x0 = np.ones(n_epochs + n_bases)
        lower_bounds = np.concatenate([np.zeros(n_epochs), np.full(n_bases, -np.inf)])
        upper_bounds = np.full(n_epochs + n_bases, np.inf)

        result = scipy.optimize.least_squares(residuals, x0, jac=jacobian, bounds=(lower_bounds, upper_bounds),
                                              method='trf')

        self.n_epochs = n_epochs
        self.scales = result.x[:n_epochs]
        self.coefficients = result.x[n_epochs:]
        self.epochs = source_data.epochs

    def apply(self, source_data: SourceEpochData) -> np.ndarray:
        if self.coefficients is None or self.scales is None:
            raise ValueError('EpochScaledBasesModel has not been fitted yet: coefficients/scales is None.')
        return np.asarray((source_data.design_matrix @ self.coefficients) * self.scales[source_data.epoch_index])

    def sample(self, pwl: np.ndarray, epoch: EpochSpectrum | None = None) -> np.ndarray:
        if self.coefficients is None or self.scales is None or self.epochs is None:
            raise ValueError('EpochScaledBasesModel has not been fitted yet.')
        if epoch is None:
            raise ValueError('EpochScaledBasesModel.sample requires an epoch: its scale factors are fitted per-epoch.')
        try:
            epoch_position = self.epochs.index(epoch)
        except ValueError as exc:
            raise ValueError('epoch was not one of the epochs this model was fitted on.') from exc
        return np.asarray(self.scales[epoch_position] * (self.coefficients @ self.bases.evaluate(pwl, epoch)))
