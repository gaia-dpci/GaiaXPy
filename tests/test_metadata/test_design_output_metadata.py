import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from gaiaxpy.config.paths import bspline_bases_file
from gaiaxpy.converter.config import _get_transposed_design_matrix
from gaiaxpy.core.config_metadata import read_config_metadata
from gaiaxpy.core.generic_functions import parse_config
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY, collect_config_metadata
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.core.version import __version__
from gaiaxpy.xp_epoch_spectra import evaluate_aij, evaluate_design
from tests.test_metadata.test_aij_output_metadata import epoch_frame, libraries


@pytest.fixture
def frame():
    return pd.DataFrame({'source_id': [42, 7],
                         'bp_pwl_neighbour': [np.array([10., 20., 30.]), None],
                         'rp_pwl_neighbour': [None, np.array([15., 25.])]})


@pytest.fixture
def provenance():
    return {'schema_version': 1, 'function': 'evaluate_aij', 'gaiaxpy_version': 'earlier-version',
            'data_release': RELEASES.dr4, 'evaluated_bands': list(BANDS), 'recover_non_nominal': False,
            'configuration_files': [{'file': 'calibrations/example.h5',
                                     'metadata': {'version': '1', 'changes': [{'description': 'Original.'}]},
                                     'file_used_for_bands': list(BANDS)}],
            'operations': [{'function': 'earlier_operation', 'details': ['keep me']}]}


def assert_same_matrices(actual, expected):
    for band in list(BANDS):
        for left, right in zip(actual[f'{band}_design'], expected[f'{band}_design'], strict=True):
            if right is None:
                assert left is None
            else:
                np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('bands', [[BANDS.bp], [BANDS.rp], list(BANDS), []])
def test_records_actual_basis_file_and_bands_without_inventing_input_provenance(frame, bands):
    for band in BANDS:
        if band not in bands:
            frame[f'{band}_pwl_neighbour'] = None
    frame.attrs['unrelated'] = {'values': [1]}
    result = evaluate_design(frame)
    metadata = result.attrs[OUTPUT_METADATA_KEY]
    assert metadata['function'] == 'evaluate_design'
    assert metadata['configuration_files'] == []
    assert metadata['data_release'] == RELEASES.dr4
    assert metadata['gaiaxpy_version'] == __version__
    operation, = metadata['operations']
    assert operation['function'] == 'evaluate_design'
    assert operation['gaiaxpy_version'] == __version__
    assert operation['data_release'] == RELEASES.dr4
    assert operation['evaluated_bands'] == bands
    expected_files = collect_config_metadata([bspline_bases_file]) if bands else []
    for entry in expected_files:
        entry['file_used_for_bands'] = bands
    assert operation['configuration_files'] == expected_files
    if bands:
        assert expected_files[0]['metadata'] == read_config_metadata(bspline_bases_file)
        assert expected_files[0]['metadata']['version'] == '1'
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
    assert 'recover_non_nominal' not in metadata
    assert OUTPUT_METADATA_KEY not in frame.attrs
    assert result.attrs['unrelated'] == frame.attrs['unrelated']


def test_preserves_existing_provenance_and_independent_nested_history(frame, provenance):
    frame.attrs[OUTPUT_METADATA_KEY] = deepcopy(provenance)
    result = evaluate_design(frame)
    metadata = result.attrs[OUTPUT_METADATA_KEY]
    assert frame.attrs[OUTPUT_METADATA_KEY] == provenance
    for key, value in provenance.items():
        if key != 'operations':
            assert metadata[key] == value
    assert metadata['operations'][:-1] == provenance['operations']
    assert metadata['operations'][-1]['function'] == 'evaluate_design'
    metadata['configuration_files'][0]['metadata']['changes'][0]['description'] = 'Changed output.'
    metadata['operations'][0]['details'].append('changed output')
    assert frame.attrs[OUTPUT_METADATA_KEY] == provenance
    frame.attrs[OUTPUT_METADATA_KEY]['evaluated_bands'].clear()
    assert metadata['evaluated_bands'] == list(BANDS)


def test_preserves_metadata_without_an_existing_operation_list(frame, provenance):
    del provenance['operations']
    frame.attrs[OUTPUT_METADATA_KEY] = deepcopy(provenance)
    result = evaluate_design(frame)
    assert len(result.attrs[OUTPUT_METADATA_KEY]['operations']) == 1
    assert frame.attrs[OUTPUT_METADATA_KEY] == provenance


def test_repeated_calls_keep_separate_operations_and_do_not_modify_previous_output(frame):
    first = evaluate_design(frame)
    original_metadata = deepcopy(first.attrs[OUTPUT_METADATA_KEY])
    second = evaluate_design(first)
    assert len(second.attrs[OUTPUT_METADATA_KEY]['operations']) == 2
    assert first.attrs[OUTPUT_METADATA_KEY] == original_metadata
    assert_same_matrices(second, first)


def test_real_design_numbers_and_input_columns_are_unchanged_by_metadata(frame, provenance):
    original = deepcopy(frame)
    without_metadata = evaluate_design(frame)
    frame.attrs[OUTPUT_METADATA_KEY] = deepcopy(provenance)
    result = evaluate_design(frame)
    assert_same_matrices(result, without_metadata)
    bases = parse_config(bspline_bases_file)
    for band, row in [(BANDS.bp, 0), (BANDS.rp, 1)]:
        expected = _get_transposed_design_matrix(original.loc[row, f'{band}_pwl_neighbour'], bases,
                                                 band).get_design_matrix().T
        np.testing.assert_array_equal(result.loc[row, f'{band}_design'], expected)
        assert expected.shape == (3 if band == BANDS.bp else 2, 51 if band == BANDS.bp else 55)
    assert list(frame.columns) == list(original.columns)
    for column in original:
        for actual, expected in zip(frame[column], original[column], strict=True):
            if isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual == expected


@pytest.mark.parametrize('missing', [None, np.nan])
def test_missing_bands_and_empty_frames_do_not_claim_a_used_basis_file(missing):
    for frame in [pd.DataFrame({'bp_pwl_neighbour': [missing], 'rp_pwl_neighbour': [missing]}),
                  pd.DataFrame(columns=['bp_pwl_neighbour', 'rp_pwl_neighbour'])]:
        operation = evaluate_design(frame).attrs[OUTPUT_METADATA_KEY]['operations'][-1]
        assert operation['evaluated_bands'] == []
        assert operation['configuration_files'] == []


@pytest.mark.parametrize('bad', [None, [], 'invalid'])
def test_rejects_invalid_input_metadata_without_mutating_it(frame, bad):
    frame.attrs[OUTPUT_METADATA_KEY] = bad
    with pytest.raises(ValueError, match='must be a dictionary'):
        evaluate_design(frame)
    assert frame.attrs[OUTPUT_METADATA_KEY] == bad


@pytest.mark.parametrize('bad', [None, {}, 'invalid'])
def test_rejects_invalid_operation_history_without_mutating_it(frame, provenance, bad):
    provenance['operations'] = bad
    frame.attrs[OUTPUT_METADATA_KEY] = deepcopy(provenance)
    with pytest.raises(ValueError, match='operations must be a list'):
        evaluate_design(frame)
    assert frame.attrs[OUTPUT_METADATA_KEY] == provenance


def test_actual_aij_to_design_pipeline_preserves_aij_provenance(epoch_frame, libraries):
    aij = evaluate_aij(epoch_frame, libraries)
    original_metadata = deepcopy(aij.attrs[OUTPUT_METADATA_KEY])
    result = evaluate_design(aij)
    metadata = result.attrs[OUTPUT_METADATA_KEY]
    assert aij.attrs[OUTPUT_METADATA_KEY] == original_metadata
    assert metadata['function'] == 'evaluate_aij'
    assert metadata['configuration_files'] == original_metadata['configuration_files']
    operation = metadata['operations'][-1]
    assert operation['function'] == 'evaluate_design'
    assert operation['evaluated_bands'] == list(BANDS)
    assert len(operation['configuration_files']) == 1
    for band in BANDS:
        assert result.loc[0, f'{band}_design'].shape[0] == len(aij.loc[0, f'{band}_pwl_neighbour'])


def test_hdf5_aij_to_design_pipeline_keeps_calibration_snapshot(tmp_path, epoch_frame, libraries):
    from contextlib import ExitStack

    from tests.test_metadata.test_aij_output_metadata import open_libraries, write_library

    scientific_metadata = {'schema_version': 1, 'version': '1', 'data_release': RELEASES.dr4,
                           'component_type': 'calibration_library', 'original_filename': 'calibrations.h5',
                           'description': 'Test calibration library.',
                           'changes': [{'version': '1', 'description': 'Initial version registration.'}]}
    path = tmp_path / 'calibrations.h5'
    write_library(path, libraries, scientific_metadata)
    with ExitStack() as stack:
        aij = evaluate_aij(epoch_frame, open_libraries(stack, path))
        original_metadata = deepcopy(aij.attrs[OUTPUT_METADATA_KEY])
        result = evaluate_design(aij)
        metadata = result.attrs[OUTPUT_METADATA_KEY]
        assert metadata['configuration_files'] == original_metadata['configuration_files']
        assert metadata['configuration_files'][0]['metadata'] == scientific_metadata
        operation = metadata['operations'][-1]
        assert operation['configuration_files'][0]['file'] != path.name
        assert operation['configuration_files'][0]['metadata']['component_type'] == 'coefficient_bases'
        assert aij.attrs[OUTPUT_METADATA_KEY] == original_metadata
        metadata['configuration_files'][0]['metadata']['changes'][0]['description'] = 'Changed.'
        assert aij.attrs[OUTPUT_METADATA_KEY] == original_metadata
