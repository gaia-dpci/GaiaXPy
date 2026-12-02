"""Samples and observing information for one partially calibrated BP/RP transit."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, CcdRow, Fov, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.satellite import fov as decode_fov
from gaiaxpy.xp_epoch_spectra.satellite import obmt as decode_obmt
from gaiaxpy.xp_epoch_spectra.satellite import row as decode_row

_REF_ARS = 30.0


@dataclass(frozen=True, eq=False)
class EpochSpectrum:
    """Hold one partially calibrated BP/RP epoch spectrum.

    Args:
        transit_id (int): Transit identifier encoding observing time, field of
            view and CCD row.
        xp (XpType): Photometer.
        window_class (XpWindowClass): Observation window class.
        gate (CcdGate): Observation gate.
        ac_win_centre (float): Across-scan window centre.
        ac_ce (float): Across-scan centring error.
        ac_rate (float): Across-scan rate.
        obs_ars (float): Observed along-scan reference-system position, used
            to calculate al_ce relative to the reference value 30.
        pwl (numpy.ndarray): One-dimensional pseudo-wavelength sample positions.
        flux (numpy.ndarray): Partially calibrated sample fluxes.
        flux_error (numpy.ndarray): Sample flux uncertainties.
        masked_samples (numpy.ndarray or None): Indices of samples flagged by upstream outlier
            detection. All sample indices may be present when an entire transit was rejected.
            None means that no outlier indices were supplied; it does not establish that upstream
            processing identified no outliers.

    Raises:
        ValueError: The sample arrays are not one-dimensional, have different
            lengths, or supplied outlier indices fall outside the sample range.

    Notes:
        Attributes cannot be reassigned, but their array contents remain mutable.
        Sample arrays are retained without copying; masked_samples is converted
        with numpy.asarray when supplied.

        Flagged samples remain present in the released epoch-spectrum arrays. SourceUpdate
        excludes them when fitting a source model.
    """
    transit_id: int
    xp: XpType
    window_class: XpWindowClass
    gate: CcdGate
    ac_win_centre: float
    ac_ce: float
    ac_rate: float
    obs_ars: float
    pwl: np.ndarray
    flux: np.ndarray
    flux_error: np.ndarray
    masked_samples: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        """Check sample-array dimensions, matching lengths and outlier index bounds.

        Notes:
            Supplied masked_samples is stored as a NumPy array. This check does not
            validate its index dtype or require a one-dimensional index array.
        """
        arrays = {'pwl': self.pwl, 'flux': self.flux, 'flux_error': self.flux_error}
        for name, array in arrays.items():
            if np.ndim(array) != 1:
                raise ValueError(f'{name} must be a 1D array, got shape {np.shape(array)}')

        lengths = {name: len(array) for name, array in arrays.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f'pwl, flux and flux_error must have the same length, got {lengths}')

        if self.masked_samples is not None:
            n_samples = len(self.pwl)
            masked_samples = np.asarray(self.masked_samples)
            if masked_samples.size and (masked_samples.min() < 0 or masked_samples.max() >= n_samples):
                raise ValueError(f'masked_samples indices must be in [0, {n_samples}), got {masked_samples}')
            object.__setattr__(self, 'masked_samples', masked_samples)

    @property
    def al_ce(self) -> float:
        """AL (along-scan) centring error, calculated as obs_ars - ref_ars,
        where ref_ars is 30.

        Returns:
            float: Derived transit value.
        """
        return self.obs_ars - _REF_ARS

    @property
    def obmt(self) -> int:
        """Onboard mission time decoded from transit_id.

        Returns:
            int: Derived transit value.
        """
        return decode_obmt(self.transit_id)

    @property
    def fov(self) -> Fov:
        """Field of view decoded from transit_id.

        Returns:
            Fov: Derived transit value.
        """
        return decode_fov(self.transit_id)

    @property
    def row(self) -> CcdRow:
        """CCD row decoded from transit_id.

        Returns:
            CcdRow: Derived transit value.
        """
        return decode_row(self.transit_id)

    @property
    def outlier_mask(self) -> np.ndarray:
        """Build a boolean mask identifying the recorded outlier samples.

        Returns:
            numpy.ndarray: New boolean array with one entry per sample. True marks
            a recorded outlier. If masked_samples is None, all entries are False.

        Notes:
            An all-False result may mean either that no samples were flagged or that no outlier
            indices were supplied. If an entire transit was rejected, every entry may be True.
        """
        mask = np.zeros(len(self.pwl), dtype=bool)
        if self.masked_samples is not None:
            mask[self.masked_samples] = True
        return mask
