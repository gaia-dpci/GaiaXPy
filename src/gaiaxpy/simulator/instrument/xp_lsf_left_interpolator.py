"""Combine S-spline core values with positive and negative LSF tails."""
import numpy as np

from gaiaxpy.simulator.instrument.s_spline_differentiable import SsplineDifferentiable
from gaiaxpy.simulator.instrument.xp_lsf_tail import XpLsfTail


class XpLsfLeftInterpolator:
    """Reconstruct the LSF from wavelength-dependent core and tail coefficients.

    The main role of this class is to provide the interpolated value, slope, and
    partial derivatives at a given (u, w) point. This class embeds an LSF bases
    combiner that provides a set of S-spline and LSF tail coefficients for the current
    wavelength sampling grid. The LSF reconstruction at the current point is done by
    the S-spline interpolator initialised in the class constructor.

    The core contributes only for -beta < coordinate < beta. Positive coordinates
    use the positive tail coefficient; zero and negative coordinates use the
    negative tail coefficient.
    """

    def __init__(self, alpha, beta):
        """Prepare the core spline and tail function.

        Args:
            alpha (float): Tail onset coordinate; the tail is zero below alpha.
            beta (float): Start of the outer inverse-square tail, greater than alpha.

        Raises:
            ValueError: beta is not greater than alpha.
        """
        self.f = SsplineDifferentiable(beta + 2.5)
        self.t = XpLsfTail(alpha, beta)
        self.beta = beta

    def get_value_batch(self, x, r, tails):
        """Evaluate all supplied pixel/wavelength combinations.

        Args:
            x (numpy.ndarray): Offsets from the dispersed image position, with shape
                (n_rows, n_wavelengths).
            r (numpy.ndarray): Coefficients with shape (n_wavelengths, n_coef + 2).
                The final two columns contain positive and negative tail coefficients.
            tails (numpy.ndarray): Tail-function values at abs(x), with the same
                shape as x. These are evaluated by XpLsf before this call.

        Returns:
            numpy.ndarray: Core plus tail values, with the same shape as x.
        """
        x = np.asarray(x)
        r = np.asarray(r)
        tails = np.asarray(tails)

        n_coef = r.shape[1] - 2

        t_pos = r[:, n_coef]
        t_neg = r[:, n_coef + 1]

        # Broadcast wavelength-dependent tail coefficients over rows.
        v = np.where(x > 0, tails * t_pos[np.newaxis, :], tails * t_neg[np.newaxis, :])

        in_range = (-self.beta < x) & (x < self.beta)

        if np.any(in_range):
            row_indices, column_indices = np.nonzero(in_range)
            coordinates = x[row_indices, column_indices]
            spline_values = self.f.get_value_batch(coordinates, r, column_indices, n_coef)
            v[row_indices, column_indices] += spline_values

        return v
