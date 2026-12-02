import numpy as np

from gaiaxpy.xp_epoch_spectra import TopHatBasis


def test_n_bases() -> None:
    basis = TopHatBasis(np.array([-3.0, -1.0, 1.0, 3.0]))
    assert basis.n_bases == 3


def test_evaluate() -> None:
    basis = TopHatBasis(np.array([-3.0, -1.0, 1.0, 3.0]))
    values = basis.evaluate(np.array([-2.0, 0.0, 2.0, 3.0]))
    assert values.shape == (3, 4)
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(values, expected)
