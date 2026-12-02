import numpy as np
import pandas as pd
import pytest

from gaiaxpy import convert
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.input_reader.input_reader import InputReader
from gaiaxpy.xp_epoch_spectra import load_epoch_spectra
from tests.conftest import _row
from tests.files.continuous import (dr3_with_missing_bp_csv_file, dr3_with_missing_bp_ecsv_file,
                                    dr3_with_missing_bp_fits_file, dr3_with_missing_bp_xml_binary_file,
                                    dr3_with_missing_bp_xml_plain_file)
from tests.files.epoch import ARCHIVE_EPOCH_SPECTRA_FILES

CONTINUOUS_ARRAY_COLUMNS = [
    'bp_coefficients', 'bp_coefficient_errors', 'bp_coefficient_correlations',
    'rp_coefficients', 'rp_coefficient_errors', 'rp_coefficient_correlations',
]
EPOCH_ARRAY_COLUMNS = [
    'bp_pseudo_wavelength', 'bp_flux', 'bp_flux_error', 'bp_masked_samples',
    'rp_pseudo_wavelength', 'rp_flux', 'rp_flux_error', 'rp_masked_samples',
]


def _is_canonical_missing(value):
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _missing_mask(frame, column):
    return [_is_canonical_missing(value) for value in frame[column]]


@pytest.mark.parametrize('input_file', [
    dr3_with_missing_bp_csv_file,
    dr3_with_missing_bp_ecsv_file,
    dr3_with_missing_bp_fits_file,
    dr3_with_missing_bp_xml_plain_file,
    dr3_with_missing_bp_xml_binary_file
], ids=['csv', 'ecsv', 'fits', 'xml-plain', 'xml-binary'])
def test_continuous_array_columns_are_normalised(input_file):
    data, _, _ = InputReader(input_file, convert, truncation=False, input_correction=False,
                             release=RELEASES.dr3).read()

    for column in CONTINUOUS_ARRAY_COLUMNS:
        for value in data[column]:
            assert isinstance(value, np.ndarray) or _is_canonical_missing(value)

    missing_bp = data.loc[data['bp_n_parameters'].isna()].iloc[0]
    for column in CONTINUOUS_ARRAY_COLUMNS:
        if column.startswith('bp_'):
            assert _is_canonical_missing(missing_bp[column])


@pytest.mark.parametrize('input_file', ARCHIVE_EPOCH_SPECTRA_FILES,
                         ids=['csv', 'ecsv', 'fits', 'xml-plain', 'xml-binary', 'parquet'])
def test_epoch_array_columns_are_normalised(input_file, anonymised_dr4_solution_id):
    if not input_file.is_file():
        pytest.skip(f'XP epoch spectra test data are not available: {input_file.name}')

    data, _, _ = InputReader(input_file, load_epoch_spectra, truncation=False, input_correction=False).read()

    for column in EPOCH_ARRAY_COLUMNS:
        for value in data[column]:
            assert isinstance(value, np.ndarray) or _is_canonical_missing(value)


@pytest.mark.parametrize('input_file', ARCHIVE_EPOCH_SPECTRA_FILES[1:],
                         ids=['ecsv', 'fits', 'xml-plain', 'xml-binary', 'parquet'])
def test_epoch_formats_have_same_missing_array_pattern(
        input_file, anonymised_dr4_solution_id):
    for required_file in (ARCHIVE_EPOCH_SPECTRA_FILES[0], input_file):
        if not required_file.is_file():
            pytest.skip(f'XP epoch spectra test data are not available: {required_file.name}')

    expected, _, _ = InputReader(ARCHIVE_EPOCH_SPECTRA_FILES[0], load_epoch_spectra, truncation=False,
                                 input_correction=False).read()

    actual, _, _ = InputReader(input_file, load_epoch_spectra, truncation=False, input_correction=False).read()

    keys = ['source_id', 'transit_id']

    expected = expected.set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()

    pd.testing.assert_index_equal(actual.index, expected.index)

    for column in EPOCH_ARRAY_COLUMNS:
        assert _missing_mask(actual, column) == _missing_mask(expected, column)


def test_dataframe_array_columns_are_normalised(mocker):
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)
    missing = _row(source_id=1, transit_id=1, n_bp_samples=None)
    populated = _row(source_id=1, transit_id=2)

    data, _, _ = InputReader(pd.DataFrame([missing, populated]), load_epoch_spectra,
                             truncation=False, input_correction=False).read()

    assert _is_canonical_missing(data.loc[0, 'bp_pseudo_wavelength'])
    assert isinstance(data.loc[1, 'bp_pseudo_wavelength'], np.ndarray)
    np.testing.assert_allclose(data.loc[1, 'bp_pseudo_wavelength'], [1.0, 2.0, 3.0])


@pytest.mark.parametrize(('content', 'reader_path'), [
    ([1], 'gaiaxpy.input_reader.input_reader.IterableReader.read'),
    ('SELECT source_id FROM gaiadr4.gaia_source', 'gaiaxpy.input_reader.input_reader.QueryReader.read')
], ids=['source-list', 'query'])
def test_archive_inputs_are_normalised_at_input_reader_boundary(mocker, content, reader_path):
    raw = pd.DataFrame([_row(source_id=1, transit_id=1, n_bp_samples=None), _row(source_id=1, transit_id=2)])
    mocker.patch(reader_path, return_value=(raw, None))
    mocker.patch('gaiaxpy.input_reader.input_reader.get_release_from_data', return_value=RELEASES.dr4)

    data, _, _ = InputReader(content, load_epoch_spectra, truncation=False, input_correction=False,
                             release=RELEASES.dr4).read()

    assert _is_canonical_missing(data.loc[0, 'bp_pseudo_wavelength'])
    assert isinstance(data.loc[1, 'bp_pseudo_wavelength'], np.ndarray)
    np.testing.assert_allclose(data.loc[1, 'bp_pseudo_wavelength'], [1.0, 2.0, 3.0])
