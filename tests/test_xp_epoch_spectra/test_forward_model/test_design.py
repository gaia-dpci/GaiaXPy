from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.xp_epoch_spectra.forward_model.design import evaluate_design

pytestmark = pytest.mark.epoch


def _sampled_basis(matrix):
    sampled_basis = Mock()
    sampled_basis.get_design_matrix.return_value = np.asarray(matrix)
    return sampled_basis


def test_evaluate_design_adds_bp_and_rp_design_matrices(mocker):
    data = pd.DataFrame({'source_id': [1, 2],
                         'transit_id': [11, 22],
                         'bp_pwl_neighbour': [np.array([1.0, 2.0]), np.array([3.0])],
                         'rp_pwl_neighbour': [np.array([4.0]), np.array([5.0, 6.0])]})

    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.parse_config', return_value=object())

    # Internal orientation is (n_coefficients, n_samples)
    evaluate = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design._get_transposed_design_matrix')
    evaluate.side_effect = [_sampled_basis([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]]),
                            _sampled_basis([[40.0, 50.0, 60.0], [41.0, 51.0, 61.0], [42.0, 52.0, 62.0]])]

    result = evaluate_design(data)

    # Assert input is not modified
    assert 'bp_design' not in data.columns
    assert 'rp_design' not in data.columns

    np.testing.assert_array_equal(result.loc[0, 'bp_design'], [[10.0, 11.0], [20.0, 21.0]])
    np.testing.assert_array_equal(result.loc[1, 'bp_design'], [[30.0, 31.0]])
    np.testing.assert_array_equal(result.loc[0, 'rp_design'], [[40.0, 41.0, 42.0]])
    np.testing.assert_array_equal(result.loc[1, 'rp_design'], [[50.0, 51.0, 52.0], [60.0, 61.0, 62.0]])


def test_evaluate_design_keeps_missing_photometer_as_none(mocker):
    data = pd.DataFrame({'bp_pwl_neighbour': [np.array([1.0, 2.0]), None],
                         'rp_pwl_neighbour': [None, np.array([3.0])]})

    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.parse_config', return_value=object())
    evaluate = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design._get_transposed_design_matrix')
    evaluate.side_effect = [_sampled_basis([[1.0, 2.0], [3.0, 4.0]]), _sampled_basis([[5.0], [6.0], [7.0]])]

    result = evaluate_design(data)

    assert result.loc[1, 'bp_design'] is None
    assert result.loc[0, 'rp_design'] is None
    assert result.loc[0, 'bp_design'].shape == (2, 2)
    assert result.loc[1, 'rp_design'].shape == (1, 3)


def test_evaluate_design_accepts_nan_as_missing(mocker):
    data = pd.DataFrame({
        'bp_pwl_neighbour': [np.nan],
        'rp_pwl_neighbour': [np.nan],
    })

    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.parse_config', return_value=object())
    evaluate = mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design._get_transposed_design_matrix')

    result = evaluate_design(data)

    assert result.loc[0, 'bp_design'] is None
    assert result.loc[0, 'rp_design'] is None
    evaluate.assert_not_called()


def test_evaluate_design_requires_neighbour_columns():
    with pytest.raises(ValueError, match='bp_pwl_neighbour'):
        evaluate_design(pd.DataFrame({'rp_pwl_neighbour': []}))


def test_evaluate_design_requires_dataframe():
    with pytest.raises(TypeError, match="'data' must be of type 'pandas.DataFrame'"):
        evaluate_design([])


def test_progress_tracks_band_completion_and_uses_shared_settings(mocker):
    from io import StringIO
    from tqdm import tqdm

    from gaiaxpy.core.generic_variables import pbar_colour, pbar_message, pbar_units

    data = pd.DataFrame({'bp_pwl_neighbour': [None], 'rp_pwl_neighbour': [None]})
    bars = []
    stream = StringIO()

    def make_progress(**kwargs):
        assert kwargs['desc'] == pbar_message['design']
        assert kwargs['unit'] == pbar_units['design']
        assert kwargs['colour'] == pbar_colour
        kwargs['file'] = stream
        bar = tqdm(**kwargs)
        bars.append(bar)
        return bar

    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.tqdm', side_effect=make_progress)
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.parse_config', return_value=object())
    evaluated = []

    def evaluate_band(pwl_values, band, bases_config):
        bar = bars[0]
        assert bar.n == len(evaluated)  # A band is counted only after its calculation finishes.
        assert bar.postfix == band.upper()
        evaluated.append(band)
        return np.array([None], dtype=object)

    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design._evaluate_band_design', side_effect=evaluate_band)
    evaluate_design(data)

    assert evaluated == ['bp', 'rp']
    assert len(bars) == 1
    assert bars[0].total == bars[0].n == 2
    assert bars[0].disable  # The context manager closed the progress bar.


def test_progress_closes_on_calculation_failure(mocker):
    from io import StringIO
    from tqdm import tqdm

    data = pd.DataFrame({'bp_pwl_neighbour': [np.array([1.])], 'rp_pwl_neighbour': [None]})
    bar = tqdm(total=2, file=StringIO())
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.tqdm', return_value=bar)
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design.parse_config', return_value=object())
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.design._evaluate_band_design',
                 side_effect=ValueError('Calculation failed'))

    with pytest.raises(ValueError, match='Calculation failed'):
        evaluate_design(data)

    assert bar.disable
    assert bar.n == 0
    assert 'bp_design' not in data.columns
