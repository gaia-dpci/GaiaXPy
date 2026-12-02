import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader import input_correction
from gaiaxpy.input_reader.input_correction import (anti_correct_coefficients, anti_correct_data, correct_coefficients,
                                                   prepare_corrections)
from gaiaxpy.input_reader.input_reader import InputReader


@pytest.fixture
def table():
    rows = []
    for xp in list(BANDS):
        for lower, upper, vector in ((-10., np.nextafter(10., -np.inf), [1., 5.]),
                                     (10., np.nextafter(20., -np.inf), [2., 7.]), (20., 30., [4., 11.])):
            rows.append({'xp': xp, 'mag_min': lower, 'mag_max': upper, 'corr': np.array(vector)})
    return pd.DataFrame(rows)


@pytest.fixture
def corrections(table):
    prepared = prepare_corrections(table)[BANDS.bp]
    return {key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in prepared.items()}


@pytest.mark.parametrize('xp', list(BANDS))
def test_same_bin_subtracts_whole_vector_without_mutating_input(table, xp):
    original = np.array([15., 100.])
    result = anti_correct_coefficients(original, prepare_corrections(table)[xp], xp)
    np.testing.assert_array_equal(result, [13., 93.])
    np.testing.assert_array_equal(original, [15., 100.])


def test_bin_crossing_restarts_from_original_array(corrections):
    original = np.array([10.5, 100.])
    result = anti_correct_coefficients(original, corrections, BANDS.bp)
    np.testing.assert_array_equal(result, [9.5, 95.])
    np.testing.assert_array_equal(correct_coefficients(result, corrections, BANDS.bp), original)


def test_one_retry_only_even_when_final_result_changes_bins_again(mocker, corrections):
    # Track function/method calls, return values and exceptions
    lookup = mocker.spy(input_correction, '_get_correction_index')
    result = anti_correct_coefficients(np.array([11., 100.]), corrections, BANDS.bp)
    # First result is [9, 93]; the retry from the original is [10, 95]. Stop here.
    np.testing.assert_array_equal(result, [10., 95.])
    assert lookup.call_count == 2


def test_retry_can_jump_more_than_one_bin(corrections):
    corrections['corr'][2] = [24., 11.]
    result = anti_correct_coefficients(np.array([25., 100.]), corrections, BANDS.bp)
    np.testing.assert_array_equal(result, [24., 95.])


def test_negative_correction_can_cross_into_a_higher_bin(corrections):
    corrections['corr'][0] = [-2., 5.]
    corrections['corr'][1] = [-3., 7.]
    result = anti_correct_coefficients(np.array([9.5, 100.]), corrections, BANDS.bp)
    np.testing.assert_array_equal(result, [12.5, 93.])


@pytest.mark.parametrize(('first', 'expected'), [(-100., [-101., 95.]), (-10., [-11., 95.]), (30., [26., 89.]),
                                                 (100., [96., 89.]), (10., [9., 95.]),
                                                 (np.nextafter(10., -np.inf),
                                                  [np.nextafter(10., -np.inf) - 1., 95.]), ])
def test_boundaries_and_out_of_range_values_are_clamped(first, expected, corrections):
    np.testing.assert_array_equal(anti_correct_coefficients(np.array([first, 100.]), corrections, BANDS.bp), expected)


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
@pytest.mark.parametrize('missing', [float('nan'), np.float32('nan'), np.float64('nan')])
def test_missing_spectrum_is_preserved(function, missing, corrections):
    assert function(missing, corrections, BANDS.bp) is missing


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
@pytest.mark.parametrize('bad', [None, 'nan', [1., 2.], (1., 2.), 1., 1, float('inf')])
def test_non_array_non_nan_values_raise(function, bad, corrections):
    with pytest.raises(TypeError, match='NumPy coefficient array or NaN'):
        function(bad, corrections, BANDS.bp)


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
@pytest.mark.parametrize(('bad', 'message'), [(np.array([]), 'Empty bp coefficient array'),
                                              (np.array([[1., 2.]]), 'one-dimensional'),
                                              (np.array(1.), 'one-dimensional'),
                                              (np.array([np.nan, 2.]), 'The first coefficient cannot be nan'),
                                              (np.array([np.inf, 2.]), 'Invalid bin parameter'),
                                              (np.array([-np.inf, 2.]), 'Invalid bin parameter'),
                                              (np.array([15.]), 'has shape')])
def test_invalid_arrays_raise(function, bad, message, corrections):
    with pytest.raises(ValueError, match=message):
        function(bad, corrections, BANDS.bp)


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32, np.int64])
def test_numpy_numeric_scalars_are_supported(function, dtype, corrections):
    coeff = np.array([15, 100], dtype=dtype)
    result = function(coeff, corrections, BANDS.bp)
    np.testing.assert_array_equal(result, [17., 107.] if function is correct_coefficients else [13., 93.])


@pytest.mark.parametrize('bad', [np.array(['15', '100']), np.array([15j, 100j])])
def test_non_real_first_coefficient_raises(bad, corrections):
    with pytest.raises(TypeError, match='should be a number'):
        anti_correct_coefficients(bad, corrections, BANDS.bp)


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
def test_gap_in_table_raises(function, corrections):
    corrections['mag_min'][1] = 12.
    with pytest.raises(ValueError, match='found 0'):
        function(np.array([11., 100.]), corrections, BANDS.bp)


@pytest.mark.parametrize('function', [correct_coefficients, anti_correct_coefficients])
def test_shared_inclusive_boundary_raises(function, corrections):
    corrections['mag_max'][0] = 10.
    with pytest.raises(ValueError, match='found 2'):
        function(np.array([10., 100.]), corrections, BANDS.bp)


def test_retry_lookup_also_rejects_an_ambiguous_boundary(corrections):
    corrections['mag_max'][0] = 10.
    with pytest.raises(ValueError, match='found 2'):
        anti_correct_coefficients(np.array([12., 100.]), corrections, BANDS.bp)


def test_zero_correction_is_identity(corrections):
    corrections['corr'][:] = 0.
    original = np.array([15., 100.])
    np.testing.assert_array_equal(anti_correct_coefficients(original, corrections, BANDS.bp), original)


def test_prepare_sorts_rows_and_does_not_modify_table(table):
    shuffled = table.iloc[::-1].copy()
    before = shuffled.copy(deep=True)
    result = prepare_corrections(shuffled)
    np.testing.assert_array_equal(result[BANDS.bp]['mag_min'], [-10., 10., 20.])
    pd.testing.assert_frame_equal(shuffled, before)


def test_missing_band_in_table_raises(table):
    with pytest.raises(ValueError, match='No corrections available'):
        prepare_corrections(table.loc[table['xp'] == BANDS.bp])


@pytest.mark.parametrize('bands', [(BANDS.bp,), (BANDS.rp,), (BANDS.bp, BANDS.rp)])
def test_dataframe_supports_available_bands_and_preserves_other_columns(mocker, table, bands):
    loader = mocker.patch('gaiaxpy.input_reader.input_correction.read_correction_file', return_value=table)
    data = pd.DataFrame({'source_id': [42, 7], 'extra': ['a', 'b']}, index=[4, 2])
    for xp in bands:
        data[f'{xp}_coefficients'] = [np.array([10.5, 100.]), np.nan]
        data[f'{xp}_coefficient_errors'] = [np.array([3., 4.]), np.nan]
    result = anti_correct_data(data)
    loader.assert_called_once_with()
    assert list(result.columns) == list(data.columns)
    pd.testing.assert_index_equal(result.index, data.index)
    pd.testing.assert_frame_equal(result[['source_id', 'extra']], data[['source_id', 'extra']])
    for xp in bands:
        np.testing.assert_array_equal(result[f'{xp}_coefficients'].iloc[0], [9.5, 95.])
        assert np.isnan(result[f'{xp}_coefficients'].iloc[1])
        np.testing.assert_array_equal(data[f'{xp}_coefficients'].iloc[0], [10.5, 100.])
        pd.testing.assert_series_equal(result[f'{xp}_coefficient_errors'], data[f'{xp}_coefficient_errors'])


def test_empty_dataframe_is_supported(mocker, table):
    mocker.patch('gaiaxpy.input_reader.input_correction.read_correction_file', return_value=table)
    data = pd.DataFrame(columns=['source_id', 'bp_coefficients'])
    pd.testing.assert_frame_equal(anti_correct_data(data), data)


@pytest.mark.parametrize(('xp', 'first', 'expected_first'), [(BANDS.bp, 9.5, 9.5 - 0.7053716528425119),
                                                             (BANDS.rp, 13., 13. - 0.9970579055979895)])
def test_real_table_bin_crossing_round_trip(xp, first, expected_first):
    corrections = prepare_corrections()[xp]
    original = np.zeros(corrections['corr'].shape[1])
    original[0] = first
    result = anti_correct_coefficients(original, corrections, xp)
    assert result[0] == pytest.approx(expected_first)
    np.testing.assert_allclose(correct_coefficients(result, corrections, xp), original, rtol=0, atol=1e-14)


def test_existing_input_reader_uses_same_table_and_addition(mocker, table):
    loader = mocker.patch('gaiaxpy.input_reader.input_reader.read_correction_file', return_value=table)
    data = pd.DataFrame({'bp_coefficients': [np.array([15., 100.])],
                         'rp_coefficients': [np.array([25., 100.])]})
    reader = InputReader(data, 'convert', truncation=False, input_correction=True, release='dr4')
    corrected = reader.correct_data(data)
    loader.assert_called_once_with()
    np.testing.assert_array_equal(corrected.bp_coefficients.iloc[0], [17., 107.])
    np.testing.assert_array_equal(corrected.rp_coefficients.iloc[0], [29., 111.])
    np.testing.assert_array_equal(data.bp_coefficients.iloc[0], [15., 100.])
