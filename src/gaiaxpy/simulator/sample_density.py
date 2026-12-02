"""Choose the number of intervals in the simulator pseudo-wavelength grid."""
from enum import Enum
from math import floor

from numpy import arange
from numpy.typing import NDArray


class SampleDensity(Enum):
    """Define grid densities over the pseudo-wavelength interval [0, 60].

    BASE, HALFPIX, MEDIUM and FINE use 60, 120, 240 and 480 intervals,
    respectively. simulate uses HALFPIX: 121 positions separated by 0.5.
    """
    BASE = 60
    HALFPIX = 120
    MEDIUM = 240
    FINE = 480

    # NB: the pseudo-wavelength range is always fixed to the [0, 60] interval.
    def get_default_sampling(self, n=None) -> NDArray:
        """Construct a pseudo-wavelength grid starting at zero.

        Args:
            n (int or None): Positive interval count overriding this member's value.
                None uses the selected density and includes both endpoints. An
                override uses spacing 60/n and rounds the sample count down from
                60/spacing before adding the initial position.

        Returns:
            numpy.ndarray: One-dimensional floating-point pseudo-wavelength grid.
        """
        if n is None:
            density_value = self.get_value()
            step = 60.0 / density_value
            return arange(density_value + 1) * step
        else:
            step = 60.0 / n
            n_samples = int(floor(60.0 / step) + 1)
            return arange(n_samples) * step

    def get_value(self) -> int:
        """Return this density's integer number of intervals."""
        return self.value
