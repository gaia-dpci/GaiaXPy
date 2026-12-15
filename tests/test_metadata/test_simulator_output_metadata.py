import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from fastavro import reader, writer

from gaiaxpy import simulate
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.config_dispatcher import SimulatorDispatcher
from gaiaxpy.core.config_metadata import read_config_metadata
from gaiaxpy.core.generic_variables import RELEASES, VALID_EXTENSIONS
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader.input_correction import anti_correct_data
from gaiaxpy.input_reader.utils import get_correction_file_path
from gaiaxpy.output import read_output_metadata
from gaiaxpy.output.continuous_spectra_data import ContinuousSpectraData
from gaiaxpy.simulator.metadata import build_simulator_metadata
from gaiaxpy.simulator.simulator import _simulate
from tests.files.simulator import simulator_input
from tests.test_simulator.test_output_formats import read_records, assert_records_match
from tests.test_simulator.utils import models_dict


@pytest.fixture
def small_config(mocker):
    config = SimulatorDispatcher().build(RELEASES.dr4)
    config['model'] = {xp: models_dict[xp][3] for xp in BANDS}
    mocker.patch('gaiaxpy.simulator.simulator.SimulatorDispatcher.build', return_value=config)
    return config


@pytest.fixture(params=[BANDS.bp, BANDS.rp, None], ids=[BANDS.bp, BANDS.rp, 'combined'])
def simulated(request, small_config):
    output, sampling = _simulate(simulator_input, np.arange(310, 1201, 1), band=request.param,
                                 save_file=False, parallel=False)
    return output, sampling


@pytest.mark.parametrize('band', [BANDS.bp, BANDS.rp, None])
@pytest.mark.parametrize('as_frame', [False, True])
def test_records_actual_files_bands_and_correction(small_config, band, as_frame):
    frame = pd.read_csv(simulator_input, comment='#', **CSV_FLOAT_PRECISION_KWARGS)
    frame.attrs[OUTPUT_METADATA_KEY] = {'input_only': {'values': [1]}}
    original = deepcopy(frame)
    output, _ = _simulate(frame if as_frame else simulator_input, np.arange(310, 1201, 1),
                          band=band, save_file=False, parallel=False)
    bands = [band] if band else list(BANDS)
    metadata = output.attrs[OUTPUT_METADATA_KEY]
    assert metadata['function'] == 'simulate'
    assert metadata['data_release'] == RELEASES.dr4
    assert metadata['gaiaxpy_version']
    assert metadata['bands'] == bands
    paths = [small_config['basis_config'], small_config['ext_bases'],
             *[small_config['model'][xp] for xp in bands]]
    entries = metadata['configuration_files']
    assert len(entries) == len(paths)
    for entry, path in zip(entries, paths, strict=True):
        expected_label = (path.relative_to(config_path).as_posix() if path.is_relative_to(config_path) else path.name)
        assert entry['file'] == expected_label
        assert entry['metadata'] == read_config_metadata(path)
        assert entry.get('external', False) == (not path.is_relative_to(config_path))
    correction = metadata['output_correction']
    assert correction['operation'] == 'subtract'
    assert correction['status'] == 'applied'
    assert correction['max_bin_retries'] == 1
    assert correction['files'] == [{'file': 'input_correction/C5PPV-204_corrections.csv',
                                    'metadata': read_config_metadata(get_correction_file_path())}]
    assert 'input_correction' not in metadata
    assert 'input_only' not in metadata
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
    pd.testing.assert_frame_equal(frame, original)
    assert frame.attrs == original.attrs


@pytest.mark.parametrize('extension', VALID_EXTENSIONS)
def test_saved_metadata_and_coefficients_match_returned_output(tmp_path, simulated, extension):
    output, _ = simulated
    original = deepcopy(output.attrs)
    output.attrs[OUTPUT_METADATA_KEY]['configuration_files'][0]['metadata']['description'] += (
            ' Unicode α é; quotes "example"; symbols & < >. ' * 100)
    expected_metadata = deepcopy(output.attrs[OUTPUT_METADATA_KEY])
    ContinuousSpectraData(output).save(True, tmp_path, 'result', extension, 'csv')
    path = tmp_path / f'result.{extension}'
    assert read_output_metadata(path) == expected_metadata
    assert_records_match(read_records(path, extension), output)
    assert output.attrs[OUTPUT_METADATA_KEY] == expected_metadata
    restored = read_output_metadata(path)
    restored['configuration_files'][0]['metadata']['version'] = 'changed'
    assert read_output_metadata(path) == expected_metadata
    if extension == 'parquet':
        schema = pq.read_schema(path).metadata
        assert OUTPUT_METADATA_KEY not in json.loads(schema[b'pandas']).get('attributes', {})
    output.attrs = original


@pytest.mark.parametrize('extension', VALID_EXTENSIONS)
def test_public_simulate_saves_identical_metadata(small_config, tmp_path, extension):
    # Use the public API, with only the expensive ensemble replaced by its test subset.
    output, _ = simulate(simulator_input, np.arange(310, 1201, 1), band=BANDS.rp,
                         output_path=tmp_path, output_file='public', output_format=extension)
    path = tmp_path / f'public.{extension}'
    assert read_output_metadata(path) == output.attrs[OUTPUT_METADATA_KEY]
    assert_records_match(read_records(path, extension), output)


@pytest.mark.parametrize('extension', VALID_EXTENSIONS)
def test_legacy_outputs_have_no_metadata(tmp_path, simulated, extension):
    output, _ = simulated
    output.attrs.pop(OUTPUT_METADATA_KEY)
    ContinuousSpectraData(output).save(True, tmp_path, 'legacy', extension, 'csv')
    path = tmp_path / f'legacy.{extension}'
    assert read_output_metadata(path) == {}
    assert_records_match(read_records(path, extension), output)


@pytest.mark.parametrize('extension', VALID_EXTENSIONS)
def test_invalid_metadata_fails_before_file_creation(tmp_path, simulated, extension):
    output, _ = simulated
    output.attrs[OUTPUT_METADATA_KEY] = ['invalid']
    with pytest.raises(ValueError, match='must be a dictionary'):
        ContinuousSpectraData(output).save(True, tmp_path, 'invalid', extension, 'csv')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('embedded', [False, True])
def test_custom_model_uses_actual_metadata_without_default_models(tmp_path, small_config, embedded):
    source = models_dict[BANDS.rp][3]
    custom = tmp_path / 'custom-rp.avro'
    with source.open('rb') as stream:
        original = reader(stream)
        schema = original.writer_schema
        records = list(original)
    metadata = read_config_metadata(models_dict[BANDS.rp][1000])
    metadata['original_filename'] = custom.name
    metadata['description'] = 'User supplied RP model.'
    with custom.open('wb') as stream:
        writer(stream, schema, records,
               metadata={OUTPUT_METADATA_KEY: json.dumps(metadata)} if embedded else None)
    output, _ = _simulate(simulator_input, np.arange(310, 1201, 1), input_model=custom,
                          save_file=False, parallel=False)
    actual = output.attrs[OUTPUT_METADATA_KEY]
    assert actual['bands'] == [BANDS.rp]
    assert actual['configuration_files'][-1] == {'file': custom.name, 'external': True,
                                                 'metadata': metadata if embedded else {}}
    assert len(actual['configuration_files']) == 3
    assert str(tmp_path) not in json.dumps(actual)


def test_builtin_configuration_metadata_is_available():
    # No simulation needed to check metadata for the full production ensembles.
    config = SimulatorDispatcher().build(RELEASES.dr4)
    metadata = build_simulator_metadata(RELEASES.dr4, config, list(config['model'].values()), BANDS,
                                        [get_correction_file_path()])
    assert all(entry['metadata'] for entry in metadata['configuration_files'])
    assert all(not entry.get('external', False) for entry in metadata['configuration_files'])


def test_metadata_is_independent_between_calls(small_config):
    kwargs = dict(sampling=np.arange(310, 1201, 1), band=BANDS.bp, save_file=False, parallel=False)
    first, _ = _simulate(simulator_input, **kwargs)
    expected = deepcopy(first.attrs)
    second, _ = _simulate(simulator_input, **kwargs)
    second.attrs[OUTPUT_METADATA_KEY]['configuration_files'][0]['metadata']['version'] = 'changed'
    second.attrs[OUTPUT_METADATA_KEY]['output_correction']['files'].clear()
    assert first.attrs == expected


@pytest.mark.parametrize('frame', [pd.DataFrame(), pd.DataFrame({f'{BANDS.bp}_coefficients': [np.nan]}),
                                   pd.DataFrame({'source_id': [1]})])
def test_no_arrays_do_not_record_an_applied_correction(frame):
    release = RELEASES.dr4
    files = []
    anti_correct_data(frame, applied_files=files)
    assert files == []
    config = SimulatorDispatcher().build(release)
    metadata = build_simulator_metadata(release, config, [models_dict[BANDS.bp][3]], [BANDS.bp], files)
    assert metadata['output_correction']['status'] == 'not_applied'
    assert metadata['output_correction']['files'] == []


def test_failed_anti_correction_is_not_recorded():
    files = []
    with pytest.raises(ValueError, match='cannot be nan'):
        anti_correct_data(pd.DataFrame({f'{BANDS.bp}_coefficients': [np.array([np.nan])]}), applied_files=files)
    assert files == []


def test_disabled_output_correction_metadata():
    config = SimulatorDispatcher().build(RELEASES.dr4)
    metadata = build_simulator_metadata(RELEASES.dr4, config, [models_dict[BANDS.bp][3]], [BANDS.bp], [],
                                        apply_coefficient_correction=False)
    correction = metadata['output_correction']
    assert correction['status'] == 'not_applied'
    assert correction['files'] == []
    assert correction['reason'] == 'Disabled by the user.'
