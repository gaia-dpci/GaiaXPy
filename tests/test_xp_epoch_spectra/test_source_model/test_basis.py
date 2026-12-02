import numpy as np

from gaiaxpy.xp_epoch_spectra import BasisSet, ConcatenatedBasis, EpochSpectrum, ScaledBasis


class DummyBasisSet(BasisSet):
    """Minimal concrete BasisSet: n_bases identity-like rows, B_k(pwl) = pwl for every k."""

    def __init__(self, n_bases: int = 2):
        self._n_bases = n_bases

    @property
    def n_bases(self) -> int:
        return self._n_bases

    def evaluate(self, pwl: np.ndarray) -> np.ndarray:
        return np.tile(pwl, (self._n_bases, 1))


def test_scaled_basis_defaults_to_constant_one(epoch_spectrum: EpochSpectrum) -> None:
    basis = ScaledBasis(DummyBasisSet(n_bases=3))
    pwl = np.arange(5.0)
    values = basis.evaluate(pwl, epoch_spectrum)
    assert basis.n_bases == 3
    np.testing.assert_array_equal(values, np.tile(pwl, (3, 1)))


def test_scaled_basis_applies_custom_scale(epoch_spectrum: EpochSpectrum) -> None:
    basis = ScaledBasis(DummyBasisSet(n_bases=2), scale=lambda e: 2.0 if e is epoch_spectrum else 0.0)
    pwl = np.arange(5.0)
    values = basis.evaluate(pwl, epoch_spectrum)
    np.testing.assert_array_equal(values, np.tile(pwl, (2, 1)) * 2.0)


def test_concatenated_basis_stacks_rows(epoch_spectrum: EpochSpectrum) -> None:
    first = ScaledBasis(DummyBasisSet(n_bases=2))
    second = ScaledBasis(DummyBasisSet(n_bases=3), scale=lambda e: 0.5)
    combined = ConcatenatedBasis([first, second])

    assert combined.n_bases == 5
    pwl = np.arange(4.0)
    values = combined.evaluate(pwl, epoch_spectrum)
    assert values.shape == (5, 4)
    np.testing.assert_array_equal(values[:2], first.evaluate(pwl, epoch_spectrum))
    np.testing.assert_array_equal(values[2:], second.evaluate(pwl, epoch_spectrum))


def test_harmonic_model_shape(epoch_spectrum: EpochSpectrum) -> None:
    # c_k(t) = a_k*sin(omega*t) + b_k*cos(omega*t): linear in (a_k, b_k) for a fixed, known omega.
    omega = 2 * np.pi / 1000.0
    shared_bases = DummyBasisSet(n_bases=3)
    harmonic = ConcatenatedBasis(
        [
            ScaledBasis(shared_bases, scale=lambda e: np.sin(omega * e.obmt)),
            ScaledBasis(shared_bases, scale=lambda e: np.cos(omega * e.obmt))
        ]
    )

    assert harmonic.n_bases == 2 * shared_bases.n_bases
    pwl = np.arange(6.0)
    values = harmonic.evaluate(pwl, epoch_spectrum)
    assert values.shape == (6, 6)
    np.testing.assert_allclose(values[:3], shared_bases.evaluate(pwl) * np.sin(omega * epoch_spectrum.obmt))
    np.testing.assert_allclose(values[3:], shared_bases.evaluate(pwl) * np.cos(omega * epoch_spectrum.obmt))
