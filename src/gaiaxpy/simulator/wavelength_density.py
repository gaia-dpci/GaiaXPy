"""Provide fixed wavelength grids for the bundled BP and RP models."""
import math
from enum import Enum
from typing import Union

import numpy as np
from numpy.typing import NDArray


class WavelengthDensity(Enum):
    """Store instrument wavelength grids in nm.

    BP_WAVE covers 310–1000 nm and RP_WAVE covers 580–1200 nm, both in
    1 nm steps with both endpoints included.
    """
    BP_WAVE = (310, 1000, 1.0)
    RP_WAVE = (580, 1200, 1.0)

    def __init__(self, wl_low: Union[float, int], wl_high: Union[float, int], wl_delta: Union[float, int]):
        """Build the grid for an enum member's wavelength limits.

        Args:
            wl_low (float): First wavelength in nm.
            wl_high (float): Upper wavelength limit in nm.
            wl_delta (float): Positive wavelength spacing in nm. The final position
                is the largest grid point not exceeding wl_high.
        """
        self.wl_low = wl_low
        self.wl_high = wl_high
        self.wl_delta = wl_delta
        self.n_samples = math.floor((self.wl_high - self.wl_low) / self.wl_delta) + 1
        self.wavelength = self.compute_wave_sampling()

    def compute_wave_sampling(self) -> NDArray:
        """Construct the member's wavelength grid from its limits and spacing.

        Returns:
            numpy.ndarray: Floating-point wavelengths in nm, with n_samples entries.
        """
        stop = self.wl_low + (self.n_samples - 1) * self.wl_delta
        return np.linspace(self.wl_low, stop, self.n_samples)

    def get_wavelength(self) -> Union[NDArray[np.int64], NDArray[np.float64]]:
        """Return the member's stored wavelength array in nm.

        Returns:
            numpy.ndarray: The cached array, rather than a new copy.
        """
        return self.wavelength
