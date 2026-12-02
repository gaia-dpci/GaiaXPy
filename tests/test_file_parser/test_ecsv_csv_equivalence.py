"""Compare CSV and ECSV values before and after GaiaXPy calculations."""
import csv
import gzip
from io import StringIO

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from gaiaxpy import PhotometricSystem, calibrate, convert, generate
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.file_parser.parse_generic import GenericParser
from gaiaxpy.input_reader.input_reader import InputReader
from tests.files.continuous import dr3_with_missing_bp_ecsv_file, dr4_mean_spectra_parquet_file
from tests.utils.utils import assert_dfs_equal


def _assert_identical_numbers(actual, expected):
    """Compare scalar and array values exactly, accepting pandas missing values."""
    actual = actual.astype(object).where(actual.notna(), np.nan)
    expected = expected.astype(object).where(expected.notna(), np.nan)
    assert_dfs_equal(actual, expected, rtol=0, atol=0)


def _write_input(path, text, compressed):
    """Write plain or gzip input without changing its numerical text."""
    if compressed:
        path = path.with_suffix(path.suffix + '.gz')
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            stream.write(text)
    else:
        path.write_text(text, encoding='utf-8')
    return path


@pytest.mark.parametrize('compressed', [False, True], ids=['plain', 'gzip'])
@pytest.mark.parametrize('float_type', ['float32', 'float64'])
@pytest.mark.parametrize('array_type', ['string', 'fixed', 'variable'])
def test_identical_numeric_text_matches_csv(tmp_path, compressed, float_type, array_type):
    # These decimal strings distinguish float64 parsing from a float32 cast,
    # including values outside float32's range. Neither file is made by
    # first casting the values to float32.
    numbers = ['1.234567891234567', '-9.876543219876543e-25', '1.0000000000000002',
               '-0.0', '1.234567891234567e100', '2.2250738585072014e-308', '5e-324',
               'nan', 'inf', '-inf', '']
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['source_id', 'signal', 'flux', 'size', 'correlation'])
    identifiers = [2 ** 53 + 1 + 2 * index for index in range(len(numbers))]
    for identifier, number in zip(identifiers, numbers, strict=True):
        array_number = '0.0' if number in ('nan', 'inf', '-inf') else number
        flux = f'[{array_number},1.234567891234567]' if number else ''
        writer.writerow([identifier, number, flux, 2, '[1,0.1234567891234567,1]'])
    body = buffer.getvalue()
    flux_subtype = {'string': '', 'fixed': f", subtype: '{float_type}[2]'",
                    'variable': f", subtype: '{float_type}[null]'"}[array_type]
    header = f'''# %ECSV 1.0
# ---
# delimiter: ','
# datatype:
# - {{name: source_id, datatype: int64}}
# - {{name: signal, datatype: {float_type}}}
# - {{name: flux, datatype: string{flux_subtype}}}
# - {{name: size, datatype: int16}}
# - {{name: correlation, datatype: string, subtype: '{float_type}[3]'}}
'''
    csv_path = _write_input(tmp_path / 'numbers.csv', body, compressed)
    ecsv_path = _write_input(tmp_path / 'numbers.ecsv', header + body, compressed)
    before = ecsv_path.read_bytes()
    parser = GenericParser()
    options = {'_array_columns': ['flux'], '_matrix_columns': [('size', 'correlation')]}
    with parser.get_input_context(csv_path) as source:
        expected = parser._parse_csv(source, **options)
    with parser.get_input_context(ecsv_path) as source:
        actual = parser._parse_ecsv(source, **options)
    assert actual['source_id'].tolist() == expected['source_id'].tolist() == identifiers
    assert actual['signal'].dtype == np.dtype('float64')
    _assert_identical_numbers(actual, expected)
    assert np.signbit(actual['signal'].iloc[3])
    assert actual['flux'].iloc[0].dtype == np.dtype('float64')
    declarations = actual.attrs['ecsv_metadata']['columns']
    assert declarations['signal']['datatype'] == float_type
    if array_type != 'string':
        assert declarations['flux']['subtype'] == f'{float_type}[{2 if array_type == "fixed" else "null"}]'
    assert declarations['correlation']['subtype'] == f'{float_type}[3]'
    assert ecsv_path.read_bytes() == before
    assert set(tmp_path.iterdir()) == {csv_path, ecsv_path}


@pytest.fixture(params=list(RELEASES))
def continuous_pair(request, tmp_path, anonymised_dr4_solution_id):
    """Use one numerical payload for both formats, including missing bands."""
    release = request.param
    if release == RELEASES.dr3:
        text = dr3_with_missing_bp_ecsv_file.read_text()
    else:
        # This fixture has float32 scalar statistics and string-valued arrays.
        data = pd.read_parquet(dr4_mean_spectra_parquet_file, engine='pyarrow')
        table = Table.from_pandas(data)
        # Keep text arrays as ordinary ECSV strings, without JSON encoding
        # the strings themselves, so removing the header produces plain CSV.
        for column in data.columns:
            if pd.api.types.is_string_dtype(data[column].dtype):
                table[column] = np.asarray(data[column].fillna(''), dtype=str)
        stream = StringIO()
        table.write(stream, format='ascii.ecsv', delimiter=',')
        text = stream.getvalue()
    body = ''.join(line for line in text.splitlines(keepends=True) if not line.startswith('#'))
    return release, text, body


@pytest.mark.parametrize('compressed', [False, True], ids=['plain', 'gzip'])
def test_normalised_coefficients_and_covariances_match_csv(continuous_pair, tmp_path, compressed):
    release, text, body = continuous_pair
    csv_path = _write_input(tmp_path / 'spectra.csv', body, compressed)
    ecsv_path = _write_input(tmp_path / 'spectra.ecsv', text, compressed)
    options = {'truncation': False, 'release': release, 'disable_info': True, 'input_correction': False}
    expected, _, _ = InputReader(csv_path, convert, **options).read()
    actual, _, _ = InputReader(ecsv_path, convert, **options).read()
    # CSV retains file column order; ECSV follows the requested order.
    _assert_identical_numbers(actual.sort_index(axis=1), expected.sort_index(axis=1))


@pytest.mark.parametrize('compressed', [False, True], ids=['plain', 'gzip'])
@pytest.mark.parametrize('function', [calibrate, convert, generate])
def test_public_results_match_csv(continuous_pair, tmp_path, compressed, function):
    release, text, body = continuous_pair
    csv_path = _write_input(tmp_path / 'spectra.csv', body, compressed)
    ecsv_path = _write_input(tmp_path / 'spectra.ecsv', text, compressed)
    options = {'release': release, 'save_file': False, 'disable_info': True, 'input_correction': False}
    if function is generate:
        options['photometric_system'] = ([PhotometricSystem.DR3_SDSS, PhotometricSystem.DR3_PanSTARRS1_Std]
                                         if release == RELEASES.dr3 else
                                         [PhotometricSystem.DR4_JKC, PhotometricSystem.DR4_DES_Std])
        expected = function(csv_path, **options)
        actual = function(ecsv_path, **options)
    else:
        options['sampling'] = np.linspace(400, 800, 5) if function is calibrate else np.linspace(1, 40, 5)
        options['with_correlation'] = True
        expected, expected_sampling = function(csv_path, **options)
        actual, actual_sampling = function(ecsv_path, **options)
        np.testing.assert_array_equal(actual_sampling, expected_sampling)
    # Equal input text should produce equal results, including errors and
    # correlations. A float32-sized tolerance would hide the regression.
    _assert_identical_numbers(actual, expected)


@pytest.mark.parametrize('identifier', [2 ** 53 + 1, 2 ** 63 - 1])
def test_large_identifiers_with_missing_values_remain_exact(tmp_path, identifier):
    # Float64 cannot represent these integers exactly. Missing rows must not
    # force the integer column through a floating-point representation.
    path = tmp_path / 'identifiers.ecsv'
    path.write_text(f'''# %ECSV 1.0
# ---
# datatype:
# - {{name: source_id, datatype: int64}}
source_id
{identifier}
""
''')
    frame, _ = GenericParser().parse_file(path, disable_info=True)
    assert frame['source_id'].dtype == pd.Int64Dtype()
    assert int(frame['source_id'].iloc[0]) == identifier
    assert pd.isna(frame['source_id'].iloc[1])
