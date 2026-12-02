from __future__ import annotations

import numpy as np

from gaiaxpy.xp_epoch_spectra.bases.base import BasisSet


class TopHatBasis(BasisSet):
    """
    Set of top-hat (boxcar) indicator functions, one per pair of adjacent knots, used for the
    neighbour dependency of the internal instrument calibration model.
    """

    def __init__(self, knots: np.ndarray):
        """
        Args:
            knots: knot positions delimiting each top-hat function, sorted in ascending order
        """
        self.knots = np.asarray(knots, dtype=float)

    @property
    def n_bases(self) -> int:
        return len(self.knots) - 1

    def evaluate(self, pwl: np.ndarray) -> np.ndarray:
        """
        Evaluate every top-hat function at the given positions: function k is 1 where
        `knots[k] <= x < knots[k+1]`, 0 otherwise.

        Args:
            pwl: positions to evaluate the bases at, shape (n_positions,)

        Returns:
            matrix B_k,i, shape (n_bases, n_positions)
        """
        pwl = np.asarray(pwl, dtype=float)
        lower = self.knots[:-1, np.newaxis]
        upper = self.knots[1:, np.newaxis]
        return ((pwl >= lower) & (pwl < upper)).astype(float)
