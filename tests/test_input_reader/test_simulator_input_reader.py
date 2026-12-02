import numpy as np
import pandas as pd
import pytest

from gaiaxpy.input_reader.input_reader import InputReader
from gaiaxpy.input_reader.required_columns import MANDATORY_INPUT_COLS
from gaiaxpy.simulator.simulator import simulate, _simulate


def read(content, function):
    return InputReader(content, function, truncation=False, input_correction=False,
                       release='dr4', disable_info=True).read()


@pytest.mark.parametrize('function', [simulate, _simulate])
@pytest.mark.parametrize('representation', [list, tuple, np.array, str])
def test_flux_arrays_are_normalised_without_mutating_input(function, representation):
    flux = representation([1., 2., 3.])
    frame = pd.DataFrame({'source_id': [42], 'flux': [flux], 'unused': ['metadata']}, index=[7])
    result, extension, release = read(frame, function)
    assert MANDATORY_INPUT_COLS[function.__name__] == ['source_id', 'flux']
    assert list(result.columns) == ['source_id', 'flux']
    assert isinstance(result.flux.iloc[0], np.ndarray)
    np.testing.assert_array_equal(result.flux.iloc[0], [1., 2., 3.])
    assert extension == 'csv'
    assert release == 'dr4'
    assert list(frame.index) == [7]
    assert list(frame.columns) == ['source_id', 'flux', 'unused']
    assert isinstance(frame.flux.iloc[0], type(flux))


@pytest.mark.parametrize('function', [simulate, _simulate])
@pytest.mark.parametrize('file_input', [False, True])
@pytest.mark.parametrize('missing', ['source_id', 'flux'])
def test_missing_required_column_is_rejected(function, file_input, missing, tmp_path):
    frame = pd.DataFrame({'source_id': [42], 'flux': ['(1., 2., 3.)']}).drop(columns=missing)
    content = frame
    if file_input:
        content = tmp_path / 'spectrum.csv'
        frame.to_csv(content, index=False)
    with pytest.raises(KeyError, match=missing):
        read(content, function)


@pytest.mark.parametrize('function', [simulate, _simulate])
def test_csv_and_dataframe_use_the_same_columns(function, tmp_path):
    frame = pd.DataFrame({'source_id': [42], 'flux': ['(1., 2., 3.)'], 'unused': [99]})
    path = tmp_path / 'spectrum.csv'
    frame.to_csv(path, index=False)
    from_file, _, _ = read(path, function)
    from_frame, _, _ = read(frame, function)
    assert list(from_file.columns) == list(from_frame.columns) == ['source_id', 'flux']
    np.testing.assert_array_equal(from_file.flux.iloc[0], from_frame.flux.iloc[0])


@pytest.mark.parametrize('content', [[42], (42,), 'SELECT * FROM table', '  select * from table'])
def test_archive_inputs_are_rejected_before_reader_creation(content, mocker):
    query = mocker.patch('gaiaxpy.input_reader.input_reader.QueryReader')
    iterable = mocker.patch('gaiaxpy.input_reader.input_reader.IterableReader')
    with pytest.raises(ValueError, match='does not support Archive inputs'):
        read(content, _simulate)
    query.assert_not_called()
    iterable.assert_not_called()
