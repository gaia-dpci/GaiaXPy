import numpy as np
import pytest
from joblib import Parallel

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.simulator.data import InputSpectrum
from gaiaxpy.simulator.miog_engine import MiogEngine


class FakeEngine:
    def __init__(self):
        self.parameters = None

    def set_parameters(self, parameters):
        self.parameters = parameters

    def get_value(self, spd):
        return spd + self.parameters


def make_engine(parameters, parallel=False):
    engine = MiogEngine.__new__(MiogEngine)
    engine.engine = FakeEngine()
    engine.parameters = parameters
    engine.parallel = parallel
    engine.disable_info = False
    return engine


def test_apply_sequential():
    engine = make_engine([np.array([1.0, 2.0]), np.array([3.0, 4.0])])
    data = [InputSpectrum(1, np.array([10.0, 20.0])), InputSpectrum(2, np.array([30.0, 40.0]))]

    result = dict(engine.apply_sequential(data, BANDS.bp))

    np.testing.assert_array_equal(result[1], [np.array([11.0, 22.0]), np.array([13.0, 24.0])])
    np.testing.assert_array_equal(result[2], [np.array([31.0, 42.0]), np.array([33.0, 44.0])])


@pytest.mark.parametrize('parallel', [False, True])
def test_quiet_execution_preserves_numeric_result(mocker, capfd, parallel):
    mocker.patch('gaiaxpy.simulator.miog_engine.Parallel', side_effect=lambda **kwargs: Parallel(n_jobs=1))
    engine = make_engine([np.array([1., 2.]), np.array([3., 4.])], parallel=parallel)
    engine.disable_info = True
    output = engine.apply([InputSpectrum(1, np.array([10., 20.]))], BANDS.bp)
    np.testing.assert_array_equal(output[0].coefficients, [12., 23.])
    printed = capfd.readouterr()
    assert printed.out == printed.err == ''


def test_apply_returns_mean_and_covariance():
    engine = make_engine([])
    engine.internal_apply = lambda data, _: iter(
        [(1, [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])])])

    data = [InputSpectrum(1, np.array([10.0, 20.0]))]
    result = engine.apply(data, BANDS.bp)  # Any band will work, the band is just for tqdm purposes

    assert len(result) == 1
    assert result[0].source_id == 1

    expected_mean = np.array([3.0, 4.0])
    expected_covariance = np.array([[4.0, 4.0], [4.0, 4.0]])

    np.testing.assert_allclose(result[0].coefficients, expected_mean)
    np.testing.assert_allclose(result[0].covariance, expected_covariance)


def test_apply_associates_results_with_correct_source():
    engine = make_engine([])

    engine.internal_apply = lambda data, _: iter([(2, [np.array([20.0]), np.array([22.0])]),
                                                  (1, [np.array([10.0]), np.array([12.0])])])

    data = [InputSpectrum(1, np.array([1.0])), InputSpectrum(2, np.array([2.0]))]

    result = engine.apply(data, BANDS.bp)

    assert result[0].source_id == 1
    np.testing.assert_allclose(result[0].coefficients, [11.0])

    assert result[1].source_id == 2
    np.testing.assert_allclose(result[1].coefficients, [21.0])
