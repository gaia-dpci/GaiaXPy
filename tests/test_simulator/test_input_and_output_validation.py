import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.output.continuous_spectra_data import ContinuousSpectraData
from gaiaxpy.simulator.simulator import _simulate
from tests.files.simulator import simulator_input
from tests.test_simulator.utils import models_dict
from tests.utils.utils import assert_dfs_equal


@pytest.mark.parametrize('sampling', [np.array([310.]), np.array([310., 310., 312.])])
def test_sampling_requires_two_strictly_increasing_wavelengths(sampling, mocker):
    reader = mocker.patch('gaiaxpy.simulator.simulator.InputReader')
    with pytest.raises(ValueError, match='at least two strictly increasing wavelengths'):
        _simulate(None, sampling, save_file=False)
    reader.assert_not_called()


@pytest.mark.parametrize(('flux', 'message'), [
    (None, 'must be a one-dimensional array of real numbers'),
    (np.ones((1, 3)), 'must be a one-dimensional array of real numbers'),
    (['invalid'] * 3, 'must be a one-dimensional array of real numbers'),
    ([1.], 'must have 3 samples to match sampling, got 1')
])
def test_invalid_flux_fails_before_model_loading(flux, message, mocker):
    frame = pd.DataFrame({'source_id': [7, 42], 'flux': [np.ones(3), flux]})
    build = mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build')
    with pytest.raises(ValueError, match=f'Flux for source_id 42 {message}'):
        _simulate(frame, np.array([310., 311., 312.]), save_file=False)
    build.assert_not_called()


@pytest.mark.parametrize('file_input', [False, True])
def test_duplicate_ids_fail_before_model_loading(file_input, tmp_path, mocker):
    frame = pd.DataFrame({'source_id': [42, 7, 42], 'flux': ['(1., 2., 3.)'] * 3})
    content = frame
    if file_input:
        content = tmp_path / 'duplicates.csv'
        frame.to_csv(content, index=False)
    build = mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build')
    with pytest.raises(ValueError, match=r'Duplicate IDs: \[42\]'):
        _simulate(content, np.array([310., 311., 312.]), save_file=False)
    build.assert_not_called()


@pytest.mark.parametrize('extension', ['unsupported'])
@pytest.mark.parametrize('explicit_format', [False, True])
def test_unsupported_format_fails_before_model_loading(extension, explicit_format, mocker):
    frame = pd.DataFrame({'source_id': [42], 'flux': [np.ones(3)]})
    mocker.patch('gaiaxpy.simulator.simulator.InputReader.read', return_value=(frame, extension, 'dr4'))
    build = mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build')
    with pytest.raises(ValueError, match=f"output format '{extension}' is not supported"):
        _simulate(frame, np.array([310., 311., 312.]),
                  output_format=extension if explicit_format else None)
    build.assert_not_called()


def test_missing_output_filename_fails_before_model_loading(mocker):
    build = mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build')
    with pytest.raises(ValueError, match='output_file cannot be None'):
        _simulate(simulator_input, np.arange(310, 1201, 1), output_file=None)
    build.assert_not_called()


@pytest.mark.parametrize('output_format', ['csv', 'CSV', '.CSV'])
def test_csv_format_is_normalised(output_format):
    assert ContinuousSpectraData.validate_output_format(output_format, 'ecsv') == 'csv'


@pytest.mark.parametrize('save_file', [False, True])
def test_non_csv_input_can_simulate_with_explicit_csv_or_no_saving(tmp_path, save_file):
    frame = pd.read_csv(simulator_input, comment='#', **CSV_FLOAT_PRECISION_KWARGS)
    from astropy.table import Table

    input_path = tmp_path / 'input.ecsv'
    Table.from_pandas(frame).write(input_path, format='ascii.ecsv', delimiter=',')
    model = models_dict[BANDS.rp][3]
    output, _ = _simulate(input_path, np.arange(310, 1201, 1), input_model=model, parallel=False,
                          save_file=save_file, output_format='csv' if save_file else 'fits',
                          output_file='result', output_path=tmp_path)
    assert list(output.source_id) == list(frame.source_id)
    assert (tmp_path / 'result.csv').exists() == save_file


def test_validation_does_not_change_numeric_output():
    frame = pd.read_csv(simulator_input, comment='#', **CSV_FLOAT_PRECISION_KWARGS)
    kwargs = dict(sampling=np.arange(310, 1201, 1), input_model=models_dict[BANDS.bp][3],
                  save_file=False, parallel=False)
    expected, _ = _simulate(simulator_input, **kwargs)
    actual, _ = _simulate(frame, **kwargs)
    assert_dfs_equal(actual, expected, atol=1e-12, rtol=1e-12)


def test_direct_save_also_rejects_unsupported_format(tmp_path):
    data = ContinuousSpectraData(pd.DataFrame({'source_id': [42]}))
    with pytest.raises(ValueError, match="output format 'unsupported' is not supported"):
        data.save(True, tmp_path, 'result', 'unsupported', 'csv')
    assert not list(tmp_path.iterdir())
