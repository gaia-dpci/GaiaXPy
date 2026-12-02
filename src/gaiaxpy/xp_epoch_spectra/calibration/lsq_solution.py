from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class LsqSolution:
    """
    Result of the LSQ fit of one instrument calibration unit. Only `parameters` is consumed by
    `InstrumentModel.evaluate`; the rest is kept for fidelity with the source data and for
    diagnostics.

    Uses identity-based equality/hashing (``eq=False``), not the dataclass-generated field-value
    comparison: the latter would crash on the numpy array fields (``parameters``/``formal_errors``
    don't support the elementwise ``==`` a generated ``__eq__`` would attempt), same reasoning as
    ``EpochSpectrum``.

    Args:
        degrees_of_freedom: degrees of freedom of the fit
        number_of_parameters: number of fitted parameters
        number_of_measurements: number of measurements used in the fit
        number_of_rejected_measurements: number of measurements rejected during the fit
        standard_deviation: standard deviation of the fit residuals
        chi_squared: chi-squared of the fit
        parameters: fitted parameter values, shape (number_of_parameters,)
    """
    degrees_of_freedom: int
    number_of_parameters: int
    number_of_measurements: int
    number_of_rejected_measurements: int
    standard_deviation: float
    chi_squared: float
    parameters: np.ndarray
