from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BasisSet(ABC):
    """
    Abstract set of basis functions evaluated at pseudo-wavelength coordinates.

    Basis functions provide a continuous representation of a source model. The
    model spectrum is expressed as a linear combination of these functions and
    propagated through the internal instrument model to predict the observed
    epoch spectrum.

    See:
        De Angeli et al. (2026), Section 3.3, Equation (2).
    """

    @property
    @abstractmethod
    def n_bases(self) -> int:
        """
        Number of basis functions in this set.
        """

    @abstractmethod
    def evaluate(self, pwl: np.ndarray) -> np.ndarray:
        """
        Evaluate every basis function at the given pseudo-wavelength positions.

        Args:
            pwl: pseudo-wavelength positions to evaluate the bases at, shape (n_positions,)

        Returns:
            matrix B_k,i, shape (n_bases, n_positions)
        """
