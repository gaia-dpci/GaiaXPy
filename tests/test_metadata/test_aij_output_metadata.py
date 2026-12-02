import json
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.xp_epoch_spectra import (CalibrationLibrary, CcdGate, XpType, XpWindowClass,
                                      evaluate_aij, load_calibration_libraries, write_calibration_libraries_hdf5)
from tests.test_xp_epoch_spectra.test_calibration.test_lazy_calibration_library import _make_calibration


@pytest.fixture
def metadata():
    return {'schema_version': 1, 'version': '1', 'component_type': 'calibration_library', 'data_release': RELEASES.dr4,
            'original_filename': 'xp_epoch_calibration_dr4.h5', 'description': 'Calibration α é. "Quotes" & < >.',
            'reference': 'A supplied reference.',
            'changes': [{'version': '1', 'description': 'Initial version registration.'}]}


@pytest.fixture
def libraries(instrument_model):
    return {xp: CalibrationLibrary(xp=xp, model=instrument_model,
                                   calibrations=[_make_calibration(instrument_model, 0, 10_000_000_000,
                                                                   value=1.5 if xp == XpType.BP else 2.5)])
            for xp in (XpType.BP, XpType.RP)}


@pytest.fixture
def epoch_frame(epoch_spectrum):
    epoch = epoch_spectrum
    row = {'source_id': 123, 'transit_id': epoch.transit_id, 'window_class': int(epoch.window_class)}
    for band in list(BANDS):
        row.update({f'{band}_obs_time': 0., f'{band}_pseudo_wavelength': epoch.pwl.copy(),
                    f'{band}_flux': epoch.flux.copy(), f'{band}_flux_error': epoch.flux_error.copy(),
                    f'{band}_gate': int(epoch.gate), f'{band}_ac_window_centre': epoch.ac_win_centre,
                    f'{band}_ac_ce': epoch.ac_ce, f'{band}_ac_rate': epoch.ac_rate,
                    f'{band}_masked_samples': np.array([], dtype=int),
                    f'{band}_ccd_info_flags': 0, f'{band}_ccd_proc_flags': 0})
    return pd.DataFrame([row])


def write_library(path, libraries, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_calibration_libraries_hdf5(libraries, path)
    if metadata is not None:
        with h5py.File(path, 'r+') as file:
            file.attrs[OUTPUT_METADATA_KEY] = json.dumps(metadata)


def open_libraries(stack, path):
    libraries = load_calibration_libraries(path)
    return {xp: stack.enter_context(library) for xp, library in libraries.items()}


def assert_matrices_equal(actual, expected):
    assert list(actual.columns) == list(expected.columns)
    np.testing.assert_array_equal(actual['source_id'], expected['source_id'])
    np.testing.assert_array_equal(actual['transit_id'], expected['transit_id'])
    for column in ('bp_a_ij', 'bp_pwl_neighbour', 'rp_a_ij', 'rp_pwl_neighbour'):
        for left, right in zip(actual[column], expected[column], strict=True):
            if right is None:
                assert left is None
            else:
                np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('band', ['bp', 'rp', None], ids=['bp', 'rp', 'both'])
@pytest.mark.parametrize('full', [False, True])
def test_real_evaluation_records_only_used_libraries_and_preserves_numbers(
        tmp_path, libraries, metadata, epoch_frame, band, full):
    path = tmp_path / 'calibrations.h5'
    write_library(path, libraries, metadata)
    if band:
        other = BANDS.rp if band == BANDS.bp else BANDS.bp
        for column in ('pseudo_wavelength', 'flux', 'flux_error'):
            epoch_frame[f'{other}_{column}'] = None
    epoch_frame.attrs[OUTPUT_METADATA_KEY] = {'input_only': {'values': [1]}}
    original = deepcopy(epoch_frame)
    expected = evaluate_aij(epoch_frame, libraries, full=full)
    with ExitStack() as stack:
        loaded = open_libraries(stack, path)
        output = evaluate_aij(epoch_frame, loaded, full=full)
        actual = output.attrs[OUTPUT_METADATA_KEY]
        bands = [band] if band else list(BANDS)
        assert actual['function'] == 'evaluate_aij'
        assert actual['data_release'] == RELEASES.dr4
        assert actual['gaiaxpy_version']
        assert actual['evaluated_bands'] == bands
        assert actual['configuration_files'] == [{'file': path.name, 'external': True,
                                                  'metadata': metadata, 'file_used_for_bands': bands}]
        assert actual['recover_non_nominal'] is False
        assert json.loads(json.dumps(actual, allow_nan=False)) == actual
        assert 'input_correction' not in actual
        assert 'input_only' not in actual
        assert str(tmp_path) not in json.dumps(actual)
        # No data changes from metadata registration or lazy loading.
        assert_matrices_equal(output, expected)
        if full:
            for column in expected.columns.difference(output.columns[:6]):
                for left, right in zip(output[column], expected[column], strict=True):
                    np.testing.assert_equal(left, right)
    pd.testing.assert_frame_equal(epoch_frame, original)
    assert epoch_frame.attrs == original.attrs


def test_different_files_with_the_same_basename_are_not_deduplicated(
        tmp_path, libraries, metadata, epoch_frame):
    paths = {xp: tmp_path / xp.name / 'calibrations.h5' for xp in libraries}
    with ExitStack() as stack:
        loaded = {}
        for xp, path in paths.items():
            write_library(path, {xp: libraries[xp]}, {**metadata, 'description': xp.name})
            loaded.update(open_libraries(stack, path))
        actual = evaluate_aij(epoch_frame, loaded).attrs[OUTPUT_METADATA_KEY]
    assert len(actual['configuration_files']) == 2
    assert [entry['file_used_for_bands'] for entry in actual['configuration_files']] == [[BANDS.bp], [BANDS.rp]]
    assert [entry['metadata']['description'] for entry in actual['configuration_files']] == ['BP', 'RP']


def test_metadata_snapshot_and_returned_dictionaries_are_independent(
        tmp_path, libraries, metadata, epoch_frame, mocker):
    path = tmp_path / 'calibrations.h5'
    write_library(path, libraries, metadata)
    with ExitStack() as stack:
        loaded = open_libraries(stack, path)
        # A copy returned to callers cannot alter the stored snapshot.
        loaded[XpType.BP].configuration_file['metadata']['version'] = 'edited'
        mocker.patch('gaiaxpy.core.output_metadata.read_config_metadata',
                     side_effect=AssertionError('Metadata must not be reread during evaluation.'))
        first = evaluate_aij(epoch_frame, loaded)
        before = deepcopy(first.attrs)
        second = evaluate_aij(epoch_frame, loaded)
        second.attrs[OUTPUT_METADATA_KEY]['configuration_files'][0]['metadata']['changes'][0]['description'] = 'edited'
        assert first.attrs == before
        assert loaded[XpType.BP].configuration_file['metadata'] == metadata
        assert loaded[XpType.RP].configuration_file['metadata'] == metadata


def test_legacy_file_has_identity_but_no_invented_metadata(tmp_path, libraries, epoch_frame):
    path = tmp_path / 'legacy.h5'
    write_library(path, libraries, None)
    with ExitStack() as stack:
        output = evaluate_aij(epoch_frame, open_libraries(stack, path))
    assert output.attrs[OUTPUT_METADATA_KEY]['configuration_files'] == [
        {'file': path.name, 'external': True, 'metadata': {}, 'file_used_for_bands': list(BANDS)}]


def test_hand_constructed_libraries_have_no_guessed_file_provenance(libraries, epoch_frame):
    output = evaluate_aij(epoch_frame, libraries)
    metadata = output.attrs[OUTPUT_METADATA_KEY]
    assert metadata['evaluated_bands'] == list(BANDS)
    assert metadata['configuration_files'] == []


def test_mixed_lazy_and_hand_constructed_libraries(tmp_path, libraries, metadata, epoch_frame):
    path = tmp_path / 'bp.h5'
    write_library(path, {XpType.BP: libraries[XpType.BP]}, metadata)
    with ExitStack() as stack:
        loaded = {**libraries, **open_libraries(stack, path)}
        output = evaluate_aij(epoch_frame, loaded)
    actual = output.attrs[OUTPUT_METADATA_KEY]
    assert actual['evaluated_bands'] == list(BANDS)
    assert len(actual['configuration_files']) == 1
    assert actual['configuration_files'][0]['file_used_for_bands'] == [BANDS.bp]


@pytest.mark.parametrize('recover', [False, True])
def test_skipped_non_nominal_calibration_is_only_recorded_when_recovered(
        tmp_path, libraries, metadata, epoch_frame, recover):
    path = tmp_path / 'calibrations.h5'
    for library in libraries.values():
        library.calibrations = [replace(calibration, gate=CcdGate.GATE05) for calibration in library.calibrations]
    write_library(path, libraries, metadata)
    epoch_frame['window_class'] = int(XpWindowClass.ONE_D)
    epoch_frame['bp_gate'] = int(CcdGate.GATE05)
    epoch_frame['rp_gate'] = int(CcdGate.GATE05)
    with ExitStack() as stack:
        output = evaluate_aij(epoch_frame, open_libraries(stack, path), recover_non_nominal=recover)
    actual = output.attrs[OUTPUT_METADATA_KEY]
    assert actual['recover_non_nominal'] is recover
    assert actual['evaluated_bands'] == (list(BANDS) if recover else [])
    assert len(actual['configuration_files']) == (1 if recover else 0)
    if recover:
        assert output['bp_a_ij'].iloc[0] is not None
    else:
        assert output['bp_a_ij'].iloc[0] is None


def test_empty_input_does_not_claim_libraries_were_used(tmp_path, libraries, metadata, epoch_frame, mocker):
    path = tmp_path / 'calibrations.h5'
    write_library(path, libraries, metadata)
    mocker.patch('gaiaxpy.xp_epoch_spectra.forward_model.aij._read_epoch_spectra_rows',
                 return_value=epoch_frame.iloc[:0])
    with ExitStack() as stack:
        output = evaluate_aij(epoch_frame, open_libraries(stack, path))
    assert output.empty
    assert output.attrs[OUTPUT_METADATA_KEY]['evaluated_bands'] == []
    assert output.attrs[OUTPUT_METADATA_KEY]['configuration_files'] == []


@pytest.mark.parametrize('invalid', ['{broken', 'null', '{}'])
def test_malformed_metadata_fails_before_calibration_datasets_load(tmp_path, libraries, invalid, mocker):
    path = tmp_path / 'invalid.h5'
    write_library(path, libraries, None)
    with h5py.File(path, 'r+') as file:
        file.attrs[OUTPUT_METADATA_KEY] = invalid
    read_model = mocker.patch(
        'gaiaxpy.xp_epoch_spectra.calibration.lazy_calibration_library._instrument_model_from_group')
    with pytest.raises(ValueError):
        load_calibration_libraries(path)
    read_model.assert_not_called()


def test_relative_source_paths_keep_package_relative_identity(tmp_path, libraries, metadata, epoch_frame, monkeypatch):
    path = tmp_path / 'epoch' / 'calibrations.h5'
    write_library(path, libraries, metadata)
    monkeypatch.setattr('gaiaxpy.core.output_metadata.config_path', tmp_path)
    monkeypatch.chdir(tmp_path)
    with ExitStack() as stack:
        loaded = open_libraries(stack, path.relative_to(tmp_path))
        output = evaluate_aij(epoch_frame, loaded)
    assert output.attrs[OUTPUT_METADATA_KEY]['configuration_files'] == [
        {'file': 'epoch/calibrations.h5', 'metadata': metadata, 'file_used_for_bands': list(BANDS)}]
