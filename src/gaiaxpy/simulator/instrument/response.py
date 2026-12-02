"""Evaluate nominal instrument response and its model-dependent changes."""
from typing import Tuple

import numpy as np

from gaiaxpy.simulator.util.utils import validate_band
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType
from gaiaxpy.simulator.util.xp_filter_distorsion_func_server import evaluate_response_basis
from gaiaxpy.simulator.util.xp_interpolator import XpInterpolator


class Response:
    """Evaluate a photometer's response on an instrument wavelength grid.

    Construction prepares the additive response and distortion bases. Calling
    set_parameters evaluates the shifted response and stores the current result.
    """

    def __init__(self, m, w: np.ndarray):
        """Prepare the response arrays and distortion coordinates.

        Args:
            m (InstrumentModel): Band, response and nominal dispersion metadata.
                The current model path expects resp_mode='Dispersed'.
            w (numpy.ndarray): One-dimensional instrument wavelengths in nm.

        Raises:
            ValueError: The band, response kind type or basis kind is invalid.
                Interpolator construction may also reject inconsistent model arrays.

        Notes:
            Hermite response bases use dispersed coordinates mapped to [-1, 1]
            over resp_wave_range. B-spline response bases use dispersed coordinates
            directly. The bundled models use the dispersed-coordinate path.
        """
        self.value = None
        self.band = validate_band(m.band)
        self.w = w
        self.cutoff = self._cutoff(m)
        interpolator = XpInterpolator(np.array(m.resp_wave), np.array(m.resp_additive))
        self.additive = np.array(interpolator.value(w))
        self.distortion_space = self._distortion_space(m)
        self.distortion_kind = self._distortion_kind(m.resp_kind)

        order = m.num_response_parameters - 1

        wn = self.distortion_space.value_aux(self.w)
        if m.resp_func != 'Bspline':
            xlo = self.distortion_space.value_aux(m.resp_wave_range['min'])
            xhi = self.distortion_space.value_aux(m.resp_wave_range['max'])
            lower, upper = min(xlo, xhi), max(xlo, xhi)
            wn = 2 * (wn - lower) / (upper - lower) - 1

        self.bases = evaluate_response_basis(m.resp_func, order, np.array(m.resp_config), wn)

    def set_parameters(self, parameters: np.ndarray):
        """Evaluate and store the response for one ensemble member.

        Args:
            parameters (numpy.ndarray): Response-basis coefficients followed by one
                wavelength-shift parameter for the cutoff. 'Exponential' response
                models exponentiate the basis sum, capped at an exponent of 700.

        Notes:
            The stored result is nominal * (distortion + 1) + additive. The nominal
            response is evaluated after shifting the relevant cutoff wavelengths.
        """
        n1 = len(parameters) - 1

        distortion_parameters = parameters[:n1]
        cutoff_parameters = parameters[n1:]

        cutoff = self._cutoff_interpolator(cutoff_parameters)
        nominal = cutoff.value(self.w)

        pre_multiplied = (np.asarray(distortion_parameters) @ self.bases)

        distortion = (self.distortion_kind(pre_multiplied) + 1.0)
        self.value = (nominal * distortion + self.additive)

    def _cutoff(self, m) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract wavelength samples on either side of the cutoff region.

        Args:
            m (InstrumentModel): Nominal response wavelengths and values.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: Lower-side wavelengths,
            upper-side wavelengths and their concatenated response values. BP uses
            wavelengths <=610 and >=625 nm; RP uses <=640 and >=655 nm.
        """
        wlo = [610, 640]
        whi = [625, 655]
        is_bp = self.band == XpCcdType.BP
        ix = 0 if is_bp else 1
        w = m.resp_wave
        r = m.resp_nominal

        lwa = w[w <= wlo[ix]]
        lwb = w[w >= whi[ix]]
        lr = np.concatenate((r[w <= wlo[ix]], r[w >= whi[ix]]))

        return lwa, lwb, lr

    def _cutoff_interpolator(self, parameters: np.ndarray) -> XpInterpolator:
        """Build the response interpolator after shifting one side of the cutoff.

        Args:
            parameters (numpy.ndarray): Shift in nm in the first entry. BP shifts
                the upper-side wavelengths; RP shifts the lower-side wavelengths.

        Returns:
            XpInterpolator: Interpolator over the shifted wavelength samples.

        Raises:
            ValueError: The band is invalid or shifted wavelengths cannot be interpolated.
        """
        shift = parameters[0]
        wa, wb, n = self.cutoff

        if self.band == XpCcdType.BP:
            wa_shifted = np.concatenate([wa, wb + shift])
        elif self.band == XpCcdType.RP:
            wa_shifted = np.concatenate([wa + shift, wb])
        else:
            raise ValueError(f'Invalid value for band: {self.band}')
        return XpInterpolator(wa_shifted, n)

    def _distortion_space(self, m):
        """Select dispersed coordinates or the identity callable.

        Args:
            m (InstrumentModel): Response mode and nominal dispersion samples.

        Returns:
            XpInterpolator or callable: Nominal dispersion for 'Dispersed'; otherwise
            the identity function. The constructor currently calls value_aux on the
            result, so the identity branch is not usable through that path.
        """
        if m.resp_mode == 'Dispersed':
            return XpInterpolator(np.array(m.df_nominal_wave), np.array(m.df_nominal_al_pos))
        else:
            return self.identity_function

    def _distortion_kind(self, kind: str):
        """Return the configured transformation of a response-basis sum.

        Args:
            kind (str): 'Exponential' selects exp(min(value, 700)); other strings
                select the identity transformation.

        Returns:
            callable: Transformation accepting a scalar or NumPy array.

        Raises:
            ValueError: kind is not a string.
        """
        if not isinstance(kind, str):
            raise ValueError(f'Invalid kind: {kind}')
        if kind == 'Exponential':
            return lambda x: np.exp(np.minimum(x, 700))
        return self.identity_function

    @staticmethod
    def identity_function(x):
        """Return the supplied value unchanged."""
        return x

    def get_value(self) -> np.ndarray:
        """Return the current response array, or None before set_parameters."""
        return self.value
