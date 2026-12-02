import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import Calibration, InstrumentModel


def test_n_bases_consistency(instrument_model: InstrumentModel) -> None:
    assert instrument_model.al_bases.n_bases == 4
    assert instrument_model.neighbour_bases.n_bases == 1


def test_evaluate_shape_and_expected_parameter_count(instrument_model: InstrumentModel,
                                                     calibration: Calibration) -> None:
    n_nb = instrument_model.neighbour_bases.n_bases
    n_al = instrument_model.al_bases.n_bases
    n_k = instrument_model.ac_polynomial_degree + 1
    n_x = instrument_model.al_flux_loss_ce_polynomial_degree + 1
    n_y = instrument_model.ac_flux_loss_ce_polynomial_degree + 1
    n_z = instrument_model.ac_flux_loss_ac_rate_polynomial_degree + 1
    assert calibration.solution.parameters.size == n_nb * n_al * n_k * n_x * n_y * n_z

    pwls = np.arange(60.0)
    a = instrument_model.evaluate(calibration, pwls, ac_pos=0.1, al_ce=0.01, ac_ce=0.0, ac_rate=0.0)

    expected_n_cols = len(instrument_model.get_all_neighbour_samples_pwls(pwls))
    assert a.shape == (60, expected_n_cols)
    assert np.isfinite(a).all()
    # Each sample contributes to exactly 2M+1 columns (one per neighbour offset).
    assert np.count_nonzero(a) <= 60 * (2 * instrument_model.n_neighbour_samples_per_side + 1)


def test_evaluate_rejects_wrong_parameter_count(instrument_model: InstrumentModel, calibration: Calibration) -> None:
    from dataclasses import replace

    bad_solution = replace(calibration.solution, parameters=np.ones(3))
    bad_calibration = replace(calibration, solution=bad_solution)
    with pytest.raises(ValueError):
        instrument_model.evaluate(bad_calibration, np.arange(60.0), ac_pos=0.0, al_ce=0.0, ac_ce=0.0, ac_rate=0.0)


def test_get_all_neighbour_samples_pwls_has_expected_values(instrument_model: InstrumentModel) -> None:
    pwls = np.array([10.0, 11.0, 12.0])
    expected = np.arange(8.0, 15.0)
    np.testing.assert_array_equal(instrument_model.get_all_neighbour_samples_pwls(pwls), expected)


def test_get_neighbour_sample_index_has_expected_values(instrument_model: InstrumentModel) -> None:
    expected = np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], ])
    np.testing.assert_array_equal(instrument_model.get_neighbour_sample_index(3), expected)


def test_evaluate_has_expected_numeric_matrix(instrument_model: InstrumentModel, calibration: Calibration) -> None:
    """
    For the simple fixture, every neighbour contribution is exactly one.

    The calibration has one neighbour top-hat basis, four AL B-splines whose values sum to one,
    no higher-order polynomial dependencies, and all four calibration parameters equal to one.
    Therefore each of the five neighbour entries contributing to a sample must be exactly one.
    """
    pwls = np.array([10.0, 11.0, 12.0])
    expected = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                         [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                         [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]])

    actual = instrument_model.evaluate(calibration, pwls, ac_pos=0.1, al_ce=0.01, ac_ce=0.0, ac_rate=0.0, )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)
