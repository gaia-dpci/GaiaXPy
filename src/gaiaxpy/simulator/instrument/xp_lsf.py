"""Reconstruct the line spread function for each instrument wavelength."""
import numpy as np

from gaiaxpy.simulator.instrument.xp_dispersion_function import XpDispersionFunction
from gaiaxpy.simulator.instrument.xp_lsf_left_interpolator import XpLsfLeftInterpolator
from gaiaxpy.simulator.instrument.xp_lsf_spline_coeffs_generator import XpLsfSplineCoeffsGenerator


class XpLsf:
    """Combine the S-spline core, tails and Gaussian term of the LSF.

    Rows correspond to pseudo-wavelength positions and columns to instrument
    wavelengths. set_parameters replaces the current LSF array.
    """
    TWOPISQRD = np.sqrt(2 * np.pi)

    def __init__(self, model, lsf_bases, x):
        """Prepare dispersion and LSF bases on the requested grids.

        Args:
            model (InstrumentModel): Band-specific dispersion and LSF dimensions.
            lsf_bases (dict): Mean and basis configuration, including core and tail
                parameters under bases['left'].
            x (tuple[numpy.ndarray, numpy.ndarray]): Pseudo-wavelength positions and
                instrument wavelengths in nm.
        """
        self.df = XpDispersionFunction(model, x[1])
        self.scg = XpLsfSplineCoeffsGenerator(model, lsf_bases, x[1])

        left_bases = lsf_bases['bases']['left']

        self.f = XpLsfLeftInterpolator(left_bases['alpha'], left_bases['beta'])

        self.u = x[0]
        self.w = x[1]

        self.n_col = x[1].size
        self.n_row = x[0].size

        self.n_params = (model.num_lsf_left_basis_functions * model.num_lsf_right_basis_functions)

        self.value = None

    def set_parameters(self, p1, p2):
        """Evaluate and store the LSF for one ensemble member.

        Args:
            p1 (numpy.ndarray): LSF basis weights followed by additional parameters.
                The first two additional entries define scale = wavelength*p1_extra[1]
                + p1_extra[0]; the third gives the Gaussian width sigma.
            p2 (numpy.ndarray): Dispersion zero point and polynomial coefficients.

        Notes:
            Coordinates are measured relative to the member's dispersed image
            position. The combined spline, tail and scaled Gaussian contributions
            are divided by scale + 1.
        """
        self.scg.set_parameters(p1)
        self.df.set_parameters(p2)

        u_shift = self.df.get_value()
        scg_value = self.scg.get_value()

        params = p1[self.n_params:]

        sigma = params[2]
        scale = self.w * params[1] + params[0]

        u0 = (self.u[:, np.newaxis] - u_shift[np.newaxis, :])

        gauss_values = (self.gauss(u0, sigma) * scale[np.newaxis, :])
        tails = self.f.t.tail(np.abs(u0))[0]

        lsf_values = self.f.get_value_batch(u0, scg_value, tails)
        norm = scale + 1.0

        self.value = (lsf_values + gauss_values) / norm[np.newaxis, :]

    def get_value(self):
        """Return the current LSF array, or None before set_parameters."""
        return self.value

    @staticmethod
    def gauss(x, sigma):
        """Evaluate a zero-centred Gaussian probability density.

        Args:
            x (float or numpy.ndarray): Offset from the Gaussian centre.
            sigma (float): Positive width, in the same coordinate units as x.

        Returns:
            float or numpy.ndarray: exp(-0.5*(x/sigma)^2) / (sqrt(2*pi)*sigma).
        """
        xn = x / sigma
        return np.exp(-xn * xn / 2.0) / (XpLsf.TWOPISQRD * sigma)
