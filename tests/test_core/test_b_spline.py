"""Regression checks for spline evaluation through GaiaXPy's design matrices."""
import numpy as np
import pandas as pd
import pytest

from gaiaxpy.config.paths import bspline_bases_file
from gaiaxpy.core.generic_functions import parse_config
from gaiaxpy.spectrum.sampled_basis_functions import populate_design_matrix


def evaluate_basis(knots, order, points):
    config = pd.DataFrame([{'knots': knots, 'order': order}])
    return populate_design_matrix(np.asarray(points), config).T


def bernstein(x):
    x = np.asarray(x)
    return np.stack([(1 - x) ** 3, 3 * x * (1 - x) ** 2,
                     3 * x ** 2 * (1 - x), x ** 3], axis=-1)


@pytest.mark.parametrize('points', [
    [0., 0.125, 0.5, 0.875, 1.],
    [1., 0.125, 0.5, 0.5, 0.],
    [-0.5, 0., 1., 1.5],
], ids=['boundaries', 'unsorted-and-repeated', 'extrapolation'])
def test_design_matrix_matches_known_cubic_polynomials(points):
    actual = evaluate_basis([0.] * 4 + [1.] * 4, 4, points)
    np.testing.assert_allclose(actual, bernstein(points), rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize('order,expected', [
    (1, [1.]), (2, [0.5, 0.5]), (3, [0.25, 0.5, 0.25]),
    (4, [0.125, 0.375, 0.375, 0.125]),
])
def test_configured_order_maps_to_degree(order, expected):
    actual = evaluate_basis([0.] * order + [1.] * order, order, [0.5])
    np.testing.assert_array_equal(actual[0], expected)


# Fixed regression values captured from the original DR4 evaluator.
DR4_EXPECTED = {'bp': [([0, 1, 2, 3],
                        [0.47058823529411764, 0.02941176470588225, 0.6666666666666666, -0.16666666666666666]),
                       ([8, 9, 10, 11],
                        [0.059027976750955946, 0.5888323001890805, 0.3479654314060604, 0.004174291653903021]),
                       ([22, 23, 24, 25],
                        [0.15899441507925752, 0.6664826689432473, 0.17452251031995572, 4.0565753941809876e-07]),
                       ([36, 37, 38, 39],
                        [0.007485381942383689, 0.3848847671850088, 0.5629929553880259, 0.04463689548458172]),
                       ([47, 48, 49, 50],
                        [-0.5114703454680017, 1.5674008736866907, -0.5617302805505191, 0.50579975233183])],
                'rp': [([0, 1, 2, 3],
                        [0.47058823529411764, 0.02941176470588225, 0.6851851851851852, -0.18518518518518517]),
                       ([10, 11, 12, 13],
                        [0.08533333333333355, 0.6306666666666669, 0.28266666666666623, 0.0013333333333333192]),
                       ([25, 26, 27, 28],
                        [0.08533333333333355, 0.6306666666666669, 0.28266666666666623, 0.0013333333333333207]),
                       ([40, 41, 42, 43],
                        [0.08533333333333243, 0.6306666666666656, 0.28266666666666845, 0.00133333333333339]),
                       ([51, 52, 53, 54],
                        [-0.2976190476190472, 0.9226190476190467, -0.09558823529411709, 0.47058823529411764])]}


@pytest.mark.parametrize('band', ['bp', 'rp'])
def test_real_dr4_basis_preserves_original_values(band):
    config = getattr(parse_config(bspline_bases_file).basisDefinition.spline, band + 'Config')
    points = [0., 15., 30., 45., 60.]
    expected = np.zeros((len(points), len(config.knots) - config.order))
    for row, (indices, values) in zip(expected, DR4_EXPECTED[band], strict=True):
        row[indices] = values
    actual = evaluate_basis(config.knots, config.order, points)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)


def test_transformation_keeps_basis_and_sample_axes():
    transform = np.array([[1., 2., 3., 4.], [4., 1., -2., 0.]])
    config = pd.DataFrame([{'knots': [0.] * 4 + [1.] * 4, 'order': 4,
                            'transformedSetDimension': 2, 'transformationMatrix': transform}])
    points = np.array([0., 0.25, 0.5, 1., 1.25])
    actual = populate_design_matrix(points, config)
    np.testing.assert_allclose(actual, transform @ bernstein(points).T)


def test_simulator_distortion_preserves_basis_and_sample_axes():
    from gaiaxpy.simulator.util.xp_filter_distorsion_func_server import evaluate_response_basis

    points = np.array([-0.25, 0., 0.5, 1., 1.25])
    expected = np.array([(1 - points) ** 2, 2 * points * (1 - points), points ** 2])
    np.testing.assert_allclose(evaluate_response_basis('Bspline', 3, np.array([0.] * 3 + [1.] * 3), points),
                               expected)
