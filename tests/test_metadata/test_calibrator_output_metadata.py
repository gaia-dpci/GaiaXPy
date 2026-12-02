import copy
import json

import numpy as np
import pandas as pd
import pytest

from gaiaxpy import calibrate
from gaiaxpy.calibrator.calibrator import _calibrate
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.config_metadata import read_config_metadata
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import collect_output_metadata
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.core.version import __version__
from gaiaxpy.input_reader.input_reader import InputReader
from gaiaxpy.input_reader.utils import get_correction_file_path
from tests.files.continuous import dr3_mean_spectra_csv_file, dr4_spectra_sample


@pytest.mark.parametrize('release,basis_type,custom', [
    (RELEASES.dr3, 'basic', False), (RELEASES.dr3, 'basic', True),
    (RELEASES.dr4, 'basic', False), (RELEASES.dr4, 'basic', True),
    (RELEASES.dr4, 'smooth', True), (RELEASES.dr4, 'value_added', True)
])
@pytest.mark.parametrize('input_correction', [False, True])
def test_calibrate_records_used_files_and_preserves_numbers(mocker, anonymised_dr4_solution_id, release,
                                                            basis_type, custom, input_correction):
    input_file = dr3_mean_spectra_csv_file if release == RELEASES.dr3 else dr4_spectra_sample
    input_df, _, _ = InputReader(input_file, calibrate, truncation=False, input_correction=False,
                                 release=release, disable_info=True).read()
    input_df = input_df.iloc[:1].copy()
    input_df.attrs['gaiaxpy_metadata'] = {'unrelated_input_metadata': True}
    original = copy.deepcopy(input_df)
    sampling = np.array([400., 600., 800.]) if custom else None
    output, positions = _calibrate(input_df, sampling=sampling, basis_type=basis_type,
                                   input_correction=input_correction, save_file=False, disable_info=True)
    metadata = output.attrs['gaiaxpy_metadata']
    assert metadata['schema_version'] == 1
    assert metadata['function'] == 'calibrate'
    assert metadata['gaiaxpy_version'] == __version__
    assert metadata['data_release'] == release
    assert metadata['basis_type'] == basis_type
    correction = metadata['input_correction']
    assert correction['requested'] is input_correction
    assert correction['status'] == ('disabled' if not input_correction else
                                    'not_applicable' if release == RELEASES.dr3 else 'applied')
    if input_correction and release == RELEASES.dr3:
        assert correction['reason'] == 'Input correction applies only to DR4 data.'
    else:
        assert 'reason' not in correction
    assert 'input_correction_requested' not in metadata
    assert 'input_corrections' not in metadata
    assert json.loads(json.dumps(metadata)) == metadata

    if custom:
        from gaiaxpy.core.generic_variables import DEFAULT_MODELS, DR4_INV_BASIS_MODELS
        models = DEFAULT_MODELS[release] if basis_type == 'basic' else DR4_INV_BASIS_MODELS[basis_type]
        expected = {f'calibrator_config/{release}/{basis_type}/{band}_{release}_{model}_{kind}.npz'
                    if basis_type == 'basic' else f'calibrator_config/{release}/{basis_type}/{model}_{kind}.npz'
                    for band, model in models.items() for kind in ('bases', 'dispersion', 'response')}
        if release == RELEASES.dr4:
            expected.add('fluxCal_DIOPS-1620_BS_opt_800K_NoErrorCorrection.npz')
    else:
        expected = {f'xp_filter/{release}/XpFilter_' +
                    ('v375wi_v142r.npz' if release == RELEASES.dr3 else 'v461z-q15_v198u-q18.npz')}
    assert {entry['file'] for entry in metadata['configuration_files']} == expected
    corrections = correction['files']
    assert [entry['file'] for entry in corrections] == (
        ['input_correction/C5PPV-204_corrections.csv'] if release == RELEASES.dr4 and input_correction else [])
    for entry in metadata['configuration_files'] + corrections:
        assert entry['metadata'] == read_config_metadata(config_path / entry['file'])
        assert entry['metadata']

    # Execute the original numerical path with metadata collection disabled.
    mocker.patch('gaiaxpy.calibrator.calibrator.collect_output_metadata', return_value={})
    unchanged, unchanged_positions = _calibrate(
        input_df, sampling=sampling, basis_type=basis_type, input_correction=input_correction,
        save_file=False, disable_info=True)
    np.testing.assert_array_equal(positions, unchanged_positions)
    assert list(output.columns) == list(unchanged.columns)
    for column in output:
        for actual, expected_value in zip(output[column], unchanged[column]):
            np.testing.assert_array_equal(actual, expected_value)
    assert {k: v for k, v in output.attrs.items() if k != 'gaiaxpy_metadata'} == {
        k: v for k, v in unchanged.attrs.items() if k != 'gaiaxpy_metadata'}
    pd.testing.assert_frame_equal(input_df, original)
    assert input_df.attrs == original.attrs


def test_public_calibrate_returns_independent_metadata():
    first, _ = calibrate(dr3_mean_spectra_csv_file, save_file=False)
    second, _ = calibrate(dr3_mean_spectra_csv_file, save_file=False)
    expected = copy.deepcopy(second.attrs['gaiaxpy_metadata'])
    assert expected['input_correction'] == {
        'requested': True, 'status': 'not_applicable',
        'reason': 'Input correction applies only to DR4 data.', 'files': []}
    first.attrs['gaiaxpy_metadata']['configuration_files'][0]['metadata']['changes'][0]['description'] = 'Edited'
    assert second.attrs['gaiaxpy_metadata'] == expected
    entry = expected['configuration_files'][0]
    assert read_config_metadata(config_path / entry['file']) == entry['metadata']


def test_legacy_config_is_listed_without_invented_metadata(tmp_path, monkeypatch):
    from gaiaxpy.core import output_metadata
    monkeypatch.setattr(output_metadata, 'config_path', tmp_path)
    path = tmp_path / 'legacy.npz'
    np.savez(path, values=np.array([1., 2.]))
    result = collect_output_metadata('calibrate', RELEASES.dr3, {BANDS.bp: {'bases': path},
                                                                 BANDS.rp: {'bases': path}})
    assert result['configuration_files'] == [{'file': 'legacy.npz', 'metadata': {}}]
    assert 'input_correction' not in result


def test_dr4_request_without_coefficients_has_an_explicit_reason():
    path = config_path / 'xp_filter/dr4/XpFilter_v461z-q15_v198u-q18.npz'
    result = collect_output_metadata('calibrate', RELEASES.dr4, path, input_correction_requested=True)
    assert result['input_correction'] == {
        'requested': True, 'status': 'not_applied',
        'reason': 'No coefficient arrays were available to correct.', 'files': []}


def test_malformed_metadata_is_not_silently_dropped(tmp_path, monkeypatch):
    from gaiaxpy.core import output_metadata
    monkeypatch.setattr(output_metadata, 'config_path', tmp_path)
    path = tmp_path / 'invalid.npz'
    np.savez(path, __gaiaxpy_metadata__=np.asarray('{invalid'))
    with pytest.raises(ValueError):
        collect_output_metadata('calibrate', RELEASES.dr3, path)


def test_input_reader_only_reports_applied_corrections(mocker):
    reader = InputReader(None, calibrate, truncation=False, input_correction=True, release=RELEASES.dr4)
    mocker.patch.object(reader, '_prepare_corrections', return_value={band: {} for band in BANDS})
    mocker.patch.object(reader, '_correct_coefficients', side_effect=lambda coeff, *_: coeff)
    missing = pd.DataFrame({'bp_coefficients': [np.nan], 'rp_coefficients': [np.nan]})
    reader.correct_data(missing)
    assert reader.applied_correction_files == []
    available = pd.DataFrame({'bp_coefficients': [np.array([1.])], 'rp_coefficients': [np.nan]})
    reader.correct_data(available)
    assert reader.applied_correction_files == [get_correction_file_path()]
    reader.correct_data(missing.iloc[:0])
    assert reader.applied_correction_files == []
    reader.input_correction = False
    reader.correct_data(available)
    assert reader.applied_correction_files == []
