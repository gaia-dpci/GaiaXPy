import numpy as np
import pytest

from gaiaxpy.simulator.instrument.lsf_basis import evaluate_lsf_mean, evaluate_right_bases


def _right_config():
    return {'dim': 2, 'pieces': 2, 'order': 3, 'knots': [0., 1., 2.],
            'coeffs': [2., -1., 5., 3., 3., 2., -2., 4., 4., 1., 3., 2.]}


def _expected_right():
    # Values of the two quadratics in each interval, including extrapolation.
    return np.array([[3., -0.25], [4., 1.], [6., 1.75], [3., 2.],
                     [3.25, 4.75], [11.25, 14.75]])


@pytest.mark.parametrize('n_bases', [1, 2])
def test_right_bases_keep_polynomial_order_and_interval_selection(n_bases):
    wavelength = np.array([-0.5, 0., 0.5, 1., 1.5, 2.5])
    actual = evaluate_right_bases(_right_config(), n_bases, wavelength)
    np.testing.assert_allclose(actual, _expected_right()[:, :n_bases], rtol=1e-14, atol=1e-15)


def test_lsf_mean_combines_bases_and_appends_tails():
    wavelength = np.array([-0.5, 0., 0.5, 1., 1.5, 2.5])
    config = {'left': {'dof': 3, 'coeffs': [1., 2., 3., 4., 5., 6.],
                       'tailPosCoeffs': [0.5], 'tailNegCoeffs': [-0.25, 0.1]},
              'right': _right_config()}
    expected = np.empty((6, 5))
    for i, (a, b) in enumerate(_expected_right()):
        expected[i, :3] = [a + 4 * b, 2 * a + 5 * b, 3 * a + 6 * b]
    expected[:, 3] = 0.5
    expected[:, 4] = -0.25 + 0.1 * wavelength
    np.testing.assert_allclose(evaluate_lsf_mean(config, 2, wavelength), expected,
                               rtol=1e-14, atol=1e-15)


def test_right_bases_reject_insufficient_configuration():
    with pytest.raises(RuntimeError, match='exceeds 2'):
        evaluate_right_bases(_right_config(), 3, np.array([0.5]))
