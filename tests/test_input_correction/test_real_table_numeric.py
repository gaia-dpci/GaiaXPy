"""Explicit bin and coefficient expectations for the C5PPV-204 table."""

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader import input_correction
from gaiaxpy.input_reader.input_correction import anti_correct_coefficients, prepare_corrections
from tests.test_simulator.test_simulator import subtract_reference_corrections

# Bin indices are zero-based within each band, sorted by mag_min.
# Expected values correspond to coefficient indices [0, 1, 2, -1].
# Both bin indices and numbers are fixed expectations, not computed by the lookup under test.
CASES = [
    pytest.param('bp', 11., 1, 1, 1,
                 [10.229056334175485, 100.44953753437554, -19.660671796203985, 9.997002747902142],
                 id='bp-same-bin'),
    pytest.param('rp', 15., 1, 1, 1,
                 [13.835147073875842, 100.0848850908584, -20.34522220437494, 10.004731056629188],
                 id='rp-same-bin'),
    pytest.param('bp', 9.5, 1, 0, 0,
                 [8.794628347157488, 100.42268840229615, -19.68957067837109, 10.003469424315309],
                 id='bp-retry-lower-bin'),
    pytest.param('rp', 13., 1, 0, 0,
                 [12.00294209440201, 100.0603353480089, -20.310602728099607, 10.002766085069045],
                 id='rp-retry-lower-bin'),
    pytest.param('bp', 10., 1, 0, 1,
                 [9.294628347157488, 100.42268840229615, -19.68957067837109, 10.003469424315309],
                 id='bp-stop-after-retry-even-if-bin-changes-again'),
    pytest.param('rp', 13.4, 1, 0, 1,
                 [12.402942094402011, 100.0603353480089, -20.310602728099607, 10.002766085069045],
                 id='rp-stop-after-retry-even-if-bin-changes-again'),
    pytest.param('bp', -100., 0, 0, 0,
                 [-100.70537165284252, 100.42268840229615, -19.68957067837109, 10.003469424315309],
                 id='bp-below-range'),
    pytest.param('rp', -100., 0, 0, 0,
                 [-100.99705790559798, 100.0603353480089, -20.310602728099607, 10.002766085069045],
                 id='rp-below-range'),
    pytest.param('bp', 1e12, 42, 42, 42,
                 [999999999998.918, 100.63644963876567, -19.547899911090536, 10.005313148661564],
                 id='bp-above-range'),
    pytest.param('rp', 1e12, 43, 43, 43,
                 [999999999998.5068, 100.2262310642389, -20.425639013415243, 9.993323817574968],
                 id='rp-above-range'),
]


@pytest.fixture(scope='module')
def real_corrections():
    # Read the actual CSV, without mocking it or altering its bounds.
    return prepare_corrections()


def original_coefficients(band, first):
    coefficients = np.zeros(51 if band == BANDS.bp else 55)
    coefficients[:3] = [first, 100., -20.]
    coefficients[-1] = 10.
    return coefficients


@pytest.mark.parametrize('band,first,initial_bin,retry_bin,final_bin,expected', CASES)
def test_real_table_selects_expected_bins_and_subtracts_expected_coefficients(
        mocker, real_corrections, band, first, initial_bin, retry_bin, final_bin, expected):
    corrections = real_corrections[band]
    original = original_coefficients(band, first)
    before = original.copy()
    assert input_correction._get_correction_index(original, corrections, band) == initial_bin

    lookup = mocker.spy(input_correction, '_get_correction_index')
    selection = mocker.spy(input_correction, '_get_correction_array')
    result = anti_correct_coefficients(original, corrections, band)

    # There are exactly two lookups, including when the retry result changes bins again.
    assert lookup.call_count == 2
    chosen_bins = [call.args[2] for call in selection.call_args_list]
    assert chosen_bins == ([initial_bin] if initial_bin == retry_bin else [initial_bin, retry_bin])
    np.testing.assert_allclose(result[[0, 1, 2, -1]], expected, rtol=0, atol=1e-12)
    # Check every coefficient against the independently specified row, not only the four literals.
    np.testing.assert_array_equal(result, original - corrections['corr'][retry_bin])
    np.testing.assert_array_equal(original, before)
    assert lookup.spy_return_list == [initial_bin, retry_bin]
    assert input_correction._get_correction_index(result, corrections, band) == final_bin


@pytest.mark.parametrize('band,first,initial_bin,retry_bin,final_bin,expected', CASES)
def test_reference_helper_has_explicit_real_table_numeric_expectations(
        real_corrections, band, first, initial_bin, retry_bin, final_bin, expected):
    original = original_coefficients(band, first)
    reference = pd.DataFrame({'source_id': [42], f'{band}_coefficients': [original]})
    before = original.copy()

    adjusted = subtract_reference_corrections(reference, band)
    result = adjusted[f'{band}_coefficients'].iloc[0]

    np.testing.assert_allclose(result[[0, 1, 2, -1]], expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result, original - real_corrections[band]['corr'][retry_bin])
    np.testing.assert_array_equal(reference[f'{band}_coefficients'].iloc[0], before)
    assert adjusted.source_id.iloc[0] == 42


@pytest.mark.parametrize('band,first', [(BANDS.bp, 9.240017556911457), (BANDS.rp, 12.3138851487055)])
def test_real_table_shared_boundary_matches_two_bins(real_corrections, band, first):
    with pytest.raises(ValueError, match='found 2'):
        input_correction._get_correction_index(original_coefficients(band, first), real_corrections[band], band)


def test_below_lower_bound_selects_first_bin():
    corrections = prepare_corrections()[BANDS.bp]
    coeff = np.zeros(51)
    coeff[0] = -100  # Below the table's minimum

    index = input_correction._get_correction_index(coeff, corrections, BANDS.bp)

    assert index == 0
