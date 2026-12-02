from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from gaiaxpy.xp_epoch_spectra.bases.base import BasisSet


class BSplineBasis(BasisSet):
    """
    B-spline basis set, as used for the mean spectrum representation and for the AL dependency of
    the internal instrument calibration model (see Appendix B of 'De Angeli, F., et al. (2026).
    Gaia Data Release 4: The BP/RP low-resolution spectral data').
    """

    def __init__(self, knots: np.ndarray, degree: int):
        """
        Args:
            knots: B-spline knot positions, in PWL, sorted in ascending order
            degree: B-spline degree
        """
        knots = np.asarray(knots, dtype=float)
        if len(knots) < 2 * degree + 2:
            raise ValueError(f'At least {2 * degree + 2} knots are needed for degree {degree}, got {len(knots)}')
        self.knots = knots
        self.degree = degree

    @property
    def n_bases(self) -> int:
        return len(self.knots) - self.degree - 1

    def evaluate(self, pwl: np.ndarray) -> np.ndarray:
        """
        Evaluate each B-spline basis function at the given pseudo-wavelengths.

        For positions below ``knots[degree]`` or above ``knots[n_bases]``,
        extend the polynomial from the first or last spline interval,
        respectively.

        Args:
            pwl: Pseudo-wavelength positions, shape ``(n_positions,)``.

        Returns:
            Array of shape ``(n_bases, n_positions)``. Each row contains
            the values of one basis function at all input positions.
        """
        design_matrix = BSpline.design_matrix(pwl, self.knots, self.degree, extrapolate=True)
        return np.asarray(design_matrix.toarray()).T
