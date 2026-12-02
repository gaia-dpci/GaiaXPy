from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.bases import BasisSet


class EpochBasis(ABC):
    """
    A set of K basis functions Phi_k(pwl, epoch), used to represent a source model as a linear
    combination sum_k b_k Phi_k(pwl, epoch) with a single, epoch-independent coefficient vector b_k.

    This generalises `gaiaxpy.xp_epoch_spectra.bases.BasisSet` (which only depends on PWL, and is shared
    with the instrument calibration model) by letting the basis functions also depend on the epoch
    spectrum they're evaluated for, e.g. its observing time (`epoch.obmt`) or any other known
    epoch covariate. As long as that dependence is on *known* covariates (not on unknowns fitted
    per epoch), the model stays linear in b_k and `SourceUpdate.solve()` remains a single LSQ solve.

    `evaluate` is always called for one epoch spectrum's own PWL array at a time. Instrument model
    neighbours belong to the same epoch spectrum, so basis evaluation is naturally scoped to one
    epoch.
    """

    @property
    @abstractmethod
    def n_bases(self) -> int:
        """
        Number of basis coefficients b_k defining this basis set.
        """

    @abstractmethod
    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        """
        Evaluate every basis function at the given PWLs, for one epoch spectrum.

        Args:
            pwl: pseudo-wavelength positions to evaluate the bases at, shape (n_positions,)
            epoch: epoch spectrum `pwl` was drawn from, available for bases whose value depends
                on epoch covariates (e.g. observing time)

        Returns:
            matrix Phi_k,i, shape (n_bases, n_positions)
        """


class ScaledBasis(EpochBasis):
    """
    Wraps a plain `BasisSet` and multiplies its output by an optional scale that can depend on the
    epoch. With the default `scale=None` (constant 1), this simply adapts a PWL-only `BasisSet`
    (e.g. `BSplineBasis`) to the `EpochBasis` interface, for a source model with no time dependence
    at all.

    With a custom `scale`, this is also the building block for a basis with a *known* time
    dependence: e.g. `ScaledBasis(bases, lambda e: math.sin(omega * e.obmt))` gives the
    `sin(omega*t) * B_k(pwl)` term of the harmonic model `c_k(t) = a_k*sin(omega*t) +
    b_k*cos(omega*t)` (for a fixed, known omega), combine it with the matching `cos` term via
    `ConcatenatedBasis` to fit `a_k`/`b_k` jointly, in a single linear solve.
    """

    def __init__(self, bases: BasisSet, scale: Callable[[EpochSpectrum], float] | None = None):
        """
        Args:
            bases: basis functions B_k to scale
            scale: function of the epoch spectrum returning the scale to apply to `bases`'
                output for that epoch. Defaults to a constant 1 (no time dependence).
        """
        self.bases = bases
        self.scale = scale

    @property
    def n_bases(self) -> int:
        return self.bases.n_bases

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        values = self.bases.evaluate(pwl)
        if self.scale is None:
            return values
        return values * self.scale(epoch)


class ConcatenatedBasis(EpochBasis):
    """
    Stacks the basis rows of several `EpochBasis` components together under one shared coefficient
    vector (`n_bases` is the sum of the components' `n_bases`), so a source model can freely combine
    different basis families or dependencies, e.g. a B-spline-in-PWL term with `sin`/`cos`-in-time
    terms (see `ScaledBasis`).
    """

    def __init__(self, components: Sequence[EpochBasis]):
        """
        Args:
            components: basis sets to concatenate, in the order their rows/coefficients appear
        """
        self.components = list(components)

    @property
    def n_bases(self) -> int:
        return sum(component.n_bases for component in self.components)

    def evaluate(self, pwl: np.ndarray, epoch: EpochSpectrum) -> np.ndarray:
        return np.concatenate([component.evaluate(pwl, epoch) for component in self.components], axis=0)
