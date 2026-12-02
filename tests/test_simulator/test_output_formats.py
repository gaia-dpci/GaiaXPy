import numpy as np
import pandas as pd
import pytest
from astropy.table import Table
from fastavro import reader

from gaiaxpy.core.generic_functions import str_to_array
from gaiaxpy.core.generic_variables import VALID_EXTENSIONS
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.output.continuous_spectra_data import ContinuousSpectraData
from gaiaxpy.simulator.simulator import _simulate
from tests.files.simulator import simulator_input
from tests.test_simulator.utils import models_dict

FORMATS = VALID_EXTENSIONS


def read_records(path, extension):
    if extension == 'csv':
        data = pd.read_csv(path, **CSV_FLOAT_PRECISION_KWARGS)
        for column in data:
            if ContinuousSpectraData._is_array_column(column):
                data[column] = data[column].map(str_to_array)
        return data.to_dict('records')
    if extension == 'parquet':
        return pd.read_parquet(path, engine='pyarrow').to_dict('records')
    if extension == 'avro':
        with path.open('rb') as stream:
            return list(reader(stream))
    table = Table.read(path, format={'ecsv': 'ascii.ecsv', 'fits': 'fits', 'xml': 'votable'}[extension])
    return [{column: row[column] for column in table.colnames} for row in table]


def assert_records_match(records, expected):
    assert len(records) == len(expected)
    for actual, wanted in zip(records, expected.to_dict('records')):
        assert list(actual) == list(wanted)
        for column, value in wanted.items():
            if column == 'source_id' or column.endswith('_n_parameters'):
                assert actual[column] == value
            else:
                np.testing.assert_allclose(actual[column], value, rtol=1e-14, atol=0)


@pytest.mark.parametrize('extension', FORMATS)
@pytest.mark.parametrize('bands', [(BANDS.bp,), (BANDS.rp,), list(BANDS)], ids=[BANDS.bp, BANDS.rp, 'combined'])
def test_output_round_trip_preserves_precision_and_input(extension, bands, tmp_path):
    data = {'source_id': [214028223342616704, 9007199254740993]}
    for band in bands:
        size = 2 if band == BANDS.bp else 3
        data[f'{band}_n_parameters'] = [size, size]
        data[f'{band}_standard_deviation'] = [1.123456789012345, 0.987654321098765]
        data[f'{band}_coefficients'] = [np.arange(size) + 0.123456789012345,
                                        -np.arange(size) - 0.987654321098765]
        data[f'{band}_coefficient_errors'] = [np.full(size, 0.123456789012345),
                                              np.full(size, 0.987654321098765)]
        data[f'{band}_coefficient_correlations'] = [np.full(size * (size - 1) // 2, -0.123456789012345),
                                                    np.full(size * (size - 1) // 2, 0.987654321098765)]
    frame = pd.DataFrame(data)
    original = frame.copy(deep=True)
    output = ContinuousSpectraData(frame)
    folder = tmp_path / 'nested'
    for _ in range(2):
        output.save(True, folder, 'result', extension, 'csv')
        assert_records_match(read_records(folder / f'result.{extension}', extension), original)
        pd.testing.assert_frame_equal(output.data, original)
        pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize('extension', FORMATS)
def test_simulator_returns_and_saves_identical_output(extension, tmp_path):
    output, _ = _simulate(simulator_input, np.arange(310, 1201, 1),
                          input_model=models_dict[BANDS.rp][3], parallel=False, output_path=tmp_path,
                          output_file='result', output_format=extension)
    assert_records_match(read_records(tmp_path / f'result.{extension}', extension), output)


@pytest.mark.parametrize('extension', FORMATS)
def test_supported_input_extension_is_selected_by_default(extension):
    assert ContinuousSpectraData.validate_output_format(None, extension) == extension


def test_ecsv_input_defaults_to_ecsv_output(tmp_path):
    frame = pd.read_csv(simulator_input, comment='#', **CSV_FLOAT_PRECISION_KWARGS)
    input_path = tmp_path / 'input.ecsv'
    Table.from_pandas(frame).write(input_path, format='ascii.ecsv', delimiter=',')
    output, _ = _simulate(input_path, np.arange(310, 1201, 1),
                          input_model=models_dict[BANDS.bp][3],
                          parallel=False, output_path=tmp_path, output_file='result')
    assert_records_match(read_records(tmp_path / 'result.ecsv', 'ecsv'), output)
