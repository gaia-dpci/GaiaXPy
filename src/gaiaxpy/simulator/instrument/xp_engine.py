"""Map photon flux through the instrument and project onto the XP bases."""
import numpy as np

from gaiaxpy.simulator.instrument.response import Response
from gaiaxpy.simulator.instrument.xp_lsf import XpLsf
from gaiaxpy.simulator.sample_density import SampleDensity
from gaiaxpy.simulator.util.xp_interpolator import XpInterpolator


class XpEngine:
    """Hold the instrument kernel for the currently selected model parameters."""
    PUPIL = 1.4510 * 0.5016  # Telescope pupil area

    def __init__(self, model, lsf_bases, d_inv, x):
        """Prepare LSF, response and projection calculations on the supplied grids.

        Args:
            model (InstrumentModel): Band-specific instrument metadata.
            lsf_bases (dict): Mean and basis LSF configuration from the YAML file.
            d_inv (numpy.ndarray): Pseudo-inverse design matrix of shape
                (n_coefficients, n_pseudo_wavelengths).
            x (tuple[numpy.ndarray, numpy.ndarray]): Pseudo-wavelength grid and
                wavelength grid in nm. The wavelength grid must be uniformly spaced.

        Notes:
            Response configuration arrays longer than two entries also supply the
            multiplicative pseudo-wavelength correction used by this implementation.
        """
        self.d_inv = d_inv
        self.left = XpLsf(model, lsf_bases, x)
        self.right = Response(model, x[1])
        self.dw = x[1][1] - x[1][0]
        self.kern = None
        self.c = model.resp_config
        self.correction = np.ones(len(x[0]))
        if len(self.c) > 2:
            ic = XpInterpolator(SampleDensity.BASE.get_default_sampling(len(self.c) - 1), self.c)
            self.correction = ic.value(x[0]) + 1.0

    def set_parameters(self, params):
        """Update the LSF, response and kernel for an ensemble member.

        Args:
            params (tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]): LSF,
                dispersion and response parameter vectors, in that order.

        Returns:
            XpEngine: This instance, with its kernel ready for evaluation.
        """
        self.left.set_parameters(params[0], params[1])
        self.right.set_parameters(params[2])
        self.set_kernel()
        return self

    def get_value(self, x):
        """Project one rebinned photon-flux spectrum onto the configured XP bases.

        Args:
            x (numpy.ndarray): Photon-flux density on the instrument wavelength grid.

        Returns:
            numpy.ndarray: Coefficient vector, calculated as d_inv @ (kernel @ x).
            set_parameters must be called first.
        """
        return self.d_inv @ (self.kern @ x)

    def get_projection_matrix(self):
        """Return the coefficient operator on the instrument photon-flux grid."""
        return self.d_inv @ self.kern

    def set_kernel(self):
        """Combine the current LSF and response into the instrument kernel.

        The kernel includes the telescope pupil area, wavelength step and stored
        pseudo-wavelength correction. Its shape is (n_pseudo_wavelengths, n_wavelengths).
        Both component models must have their parameters set first.
        """
        left_value = self.left.get_value()
        right_value = self.right.get_value() * (self.PUPIL * self.dw)
        im = left_value * right_value
        im *= self.correction[:, np.newaxis]
        self.kern = im
