"""Check the basis calculations used by the simulator without wrapper objects."""
import numpy as np
import pytest

from gaiaxpy.simulator.instrument.s_spline_differentiable import SsplineDifferentiable
from gaiaxpy.simulator.sample_density import SampleDensity
from gaiaxpy.simulator.util.basis_function_util import BasisFunctionUtil
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType
from gaiaxpy.simulator.util.xp_filter_distorsion_func_server import evaluate_response_basis


@pytest.mark.parametrize('transformed', [False, True])
@pytest.mark.parametrize('band', [XpCcdType.BP, XpCcdType.RP])
def test_npz_basis_recovers_known_polynomial_coefficients(tmp_path, band, transformed):
    prefix = 'basisDefinition/spline'
    config = {f'{prefix}/type': 'BSpline'}
    matrices = {}
    for index, name in enumerate(('bp', 'rp'), start=1):
        key = f'{prefix}/{name}Config'
        config[f'{key}/knots'] = [0.] * 4 + [60.] * 4
        config[f'{key}/order'] = 4
        matrix = np.array([[index, 2., 0., 0.], [0., 1., -1., 0.],
                           [0., 0., 1., 3.], [0., 0., 0., 1.]])
        matrices[name] = matrix
        if transformed:
            config[f'{key}/transformationMatrix'] = matrix.ravel()
    path = tmp_path / 'bases.npz'
    np.savez(path, **config)
    sampling, inverse = BasisFunctionUtil(path).get_configuration(band, SampleDensity.HALFPIX)
    np.testing.assert_array_equal(sampling, np.arange(121) / 2)
    x = sampling / 60.
    design = np.column_stack(((1 - x) ** 3, 3 * x * (1 - x) ** 2,
                              3 * x ** 2 * (1 - x), x ** 3))
    if transformed:
        design = design @ matrices[str(band).lower()].T
    coefficients = np.array([2., -3., 0.25, 4.])
    np.testing.assert_allclose(inverse @ (design @ coefficients), coefficients,
                               rtol=2e-13, atol=2e-13)


def test_basis_configuration_rejects_unrecognised_spline_type(tmp_path):
    path = tmp_path / 'bases.npz'
    np.savez(path, **{'basisDefinition/spline/type': 'Unknown'})
    with pytest.raises(RuntimeError, match='Unrecognised type'):
        BasisFunctionUtil(path)


@pytest.mark.parametrize('order,width', [(2, 1.), (17, 5.286), (18, 5.4623), (100, 13.7705)])
def test_hermite_response_matches_normalised_recurrence(order, width):
    # Independent recurrence used by the previous simulator implementation.
    positions = np.array([-1.25, -1., -0.5, 0., 0.25, 1., 1.25])
    x = positions * width
    expected = [np.pi ** -0.25 * np.exp(-x ** 2 / 2)]
    expected.append(np.sqrt(2.) * x * expected[0])
    for n in range(2, order):
        expected.append(np.sqrt(2. / n) * x * expected[-1]
                        - np.sqrt((n - 1.) / n) * expected[-2])
    actual = evaluate_response_basis('Hermite', order, None, positions)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)


def test_response_basis_rejects_unknown_kind():
    with pytest.raises(ValueError, match='not implemented'):
        evaluate_response_basis('Unknown', 3, None, np.array([0.]))


@pytest.mark.parametrize('single_point', [False, True])
def test_lsf_batch_preserves_original_values(single_point):
    coordinates = np.array([-3., -2., -1.75, -1.5, 0., 1.75, 2., 3., 5.])
    rows = np.arange(len(coordinates)) % 3
    coefficients = np.arange(42, dtype=float).reshape(3, 14) / 7
    # Captured before removing the unused derivative and scalar calculations.
    expected = np.array([0., 0., 0.010416666666666666, 0., 4.208333333333334,
                         9.285714285714285, 1.4285714285714286, 6., 8.041666666666666])
    if single_point:
        coordinates, rows, expected = coordinates[4:5], rows[4:5], expected[4:5]
    actual = SsplineDifferentiable(2).get_value_batch(coordinates, coefficients, rows, 12)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
