"""Evaluate the dispersed image position for one instrument-model member."""
import numpy as np

from gaiaxpy.simulator.util.xp_interpolator import XpInterpolator


class XpDispersionFunction:
    """Combine nominal dispersion with a polynomial change and zero point."""

    def __init__(self, model, w):
        """Sample nominal dispersion and prepare reciprocal-wavelength offsets.

        Args:
            model (InstrumentModel): Nominal wavelength/position arrays and the
                reference wavelength df_wave_ref, in nm.
            w (numpy.ndarray): One-dimensional instrument wavelengths in nm.
        """
        xp_interpolator = XpInterpolator(model.df_nominal_wave, model.df_nominal_al_pos)

        self.nominal = (np.asarray(xp_interpolator.value_aux(w)) - 30.0)
        self.wmap = (1.0 / w - 1.0 / model.df_wave_ref)

        self.value = None

    def set_parameters(self, parameters):
        """Evaluate and store dispersed image positions for one parameter vector.

        Args:
            parameters (numpy.ndarray): Zero-point offset in the first entry,
                followed by polynomial coefficients in increasing-power order.
                The polynomial variable is 1/wavelength - 1/df_wave_ref.

        Notes:
            The polynomial scales nominal_position - 30, then parameters[0] + 30
            is added to obtain the dispersed position.
        """
        zp = parameters[0] + 30.0
        distortion = np.polynomial.polynomial.polyval(self.wmap, parameters[1:])

        self.value = distortion * self.nominal + zp

    def get_value(self):
        """Return current dispersed positions, or None before set_parameters."""
        return self.value
