"""Wrap the cubic interpolators used by the simulator instrument models."""
import numpy as np
from scipy.interpolate import CubicSpline, interp1d


class XpInterpolator:
    """Prepare natural cubic interpolation and a linear error fallback.

    The value attribute is a SciPy CubicSpline with natural boundary conditions
    and cubic extrapolation enabled. value_aux tries that spline first and uses
    the linear interpolator only if evaluation raises ValueError.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray):
        """Build cubic and linear interpolators from the same samples.

        Args:
            x (numpy.ndarray): One-dimensional, strictly increasing sample positions.
            y (numpy.ndarray): Sample values matching x along the first axis.

        Raises:
            ValueError: SciPy rejects the sample positions or values.
        """
        self.value = CubicSpline(x, y, bc_type='natural')

        # Linear Interpolator for extrapolation
        self.uli = interp1d(x, y, kind='linear', fill_value='extrapolate')

    def value_aux(self, x: float) -> float:
        """Evaluate the cubic spline, falling back to linear on ValueError.

        Args:
            x (float or numpy.ndarray): Positions to evaluate.

        Returns:
            numpy.ndarray: Interpolated values. Positions outside the sample range
            normally use cubic extrapolation; being outside the range does not
            itself trigger the linear fallback.
        """
        try:
            return self.value(x)
        except ValueError:  # Catch out-of-bounds error for interpolation
            return self.uli(x)
