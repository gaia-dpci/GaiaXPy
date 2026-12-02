import copy
import json
from shutil import copyfile

import pandas as pd
import pytest

from gaiaxpy import generate, PhotometricSystem
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.config_metadata import read_config_metadata
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.pandas_compat import CSV_FLOAT_PRECISION_KWARGS
from gaiaxpy.core.version import __version__
from gaiaxpy.generator.generator import _generate
from gaiaxpy.photometric_system.photometric_system import __load_additional_systems, remove_additional_systems
from tests.files.continuous import dr3_mean_spectra_csv_file, dr4_mean_spectra_parquet_file
from tests.files.paths import input_files_path


def input_frame(release):
    frame = (pd.read_csv(dr3_mean_spectra_csv_file, **CSV_FLOAT_PRECISION_KWARGS) if release == RELEASES.dr3 else
             pd.read_parquet(dr4_mean_spectra_parquet_file)).iloc[:1].copy()
    return frame


def assert_embedded_files(metadata):
    entries = metadata['configuration_files'] + metadata['input_correction']['files'] + metadata['error_correction'][
        'files']
    for entry in entries:
        assert entry['metadata'] == read_config_metadata(config_path / entry['file'])
        assert entry['metadata']
    assert json.loads(json.dumps(metadata)) == metadata


@pytest.mark.parametrize('release', RELEASES)
@pytest.mark.parametrize('input_correction', [False, True])
@pytest.mark.parametrize('error_correction', [False, True])
def test_multiple_systems_record_files_and_preserve_numbers(
        mocker, anonymised_dr4_solution_id, release, input_correction, error_correction):
    systems = ([PhotometricSystem.DR3_SDSS, PhotometricSystem.DR3_JKC] if release == RELEASES.dr3 else
               [PhotometricSystem.DR4_SDSS, PhotometricSystem.DR4_DES])
    data = input_frame(release)
    data['extra'] = [42]
    data.attrs['gaiaxpy_metadata'] = {'input_only': True}
    original = copy.deepcopy(data)
    output = generate(data, systems, input_correction=input_correction, error_correction=error_correction,
                      additional_columns=['extra'], save_file=False)
    metadata = output.attrs['gaiaxpy_metadata']
    assert metadata['function'] == 'generate'
    assert metadata['data_release'] == release
    assert metadata['gaiaxpy_version'] == __version__
    assert [record['system'] for record in metadata['photometric_systems']] == [s.get_system_full_label() for s in
                                                                                systems]
    assert metadata['input_correction']['requested'] is input_correction
    assert metadata['input_correction']['status'] == ('disabled' if not input_correction else
                                                      'not_applicable' if release == RELEASES.dr3 else 'applied')
    correction = metadata['error_correction']
    assert correction['requested'] is error_correction
    assert correction['status'] == ('applied' if error_correction else 'disabled')
    assert {record['system'] for record in correction['systems']} == (
        {s.get_system_full_label() for s in systems} if error_correction else set())
    assert all(record['passbands'] for record in correction['systems'])
    assert metadata['standardisation'] == []
    assert len(metadata['reference_photometric_systems']) == int(error_correction)
    assert len(metadata['configuration_files']) == 2 + int(error_correction)
    if release == RELEASES.dr4 and error_correction:
        assert metadata['reference_photometric_systems'][0]['file'] == 'filters/dr4_c5ppv200/GaiaVega.gaiaxpy_dr4.yaml'
    assert_embedded_files(metadata)
    assert output['extra'].tolist() == [42]

    mocker.patch('gaiaxpy.generator.generator.build_generator_metadata', return_value={})
    unchanged = generate(data, systems, input_correction=input_correction, error_correction=error_correction,
                         additional_columns=['extra'], save_file=False)
    pd.testing.assert_frame_equal(output, unchanged)
    pd.testing.assert_frame_equal(data, original)
    assert data.attrs == original.attrs


def test_dr3_standardisation_tracks_offsets_and_colour_equations():
    systems = [PhotometricSystem.DR3_JKC_Std, PhotometricSystem.DR3_SDSS_Std]
    output = generate(input_frame(RELEASES.dr3), systems, save_file=False)
    metadata = output.attrs['gaiaxpy_metadata']
    for system in systems:
        methods = {r['method'] for r in metadata['standardisation'] if r['system'] == system.get_system_full_label()}
        assert methods == {'flux_bias', 'colour_equation'}
    assert {entry['file'] for entry in metadata['configuration_files'] if 'colour_eq_files' in entry['file']} == {
        'colour_eq_files/dr3/DR3_JkcStd_colour_eq.yaml', 'colour_eq_files/dr3/DR3_SdssStd_colour_eq.yaml'}
    assert metadata['reference_photometric_systems'] == []
    assert_embedded_files(metadata)


def test_dr4_polynomial_standardisation_records_gaia_200_without_dr3_equations(anonymised_dr4_solution_id):
    systems = [PhotometricSystem.DR4_SDSS_Std, PhotometricSystem.DR4_DES_Std]
    output = generate(input_frame(RELEASES.dr4), systems, save_file=False)
    metadata = output.attrs['gaiaxpy_metadata']
    assert {(r['system'], r['method']) for r in metadata['standardisation']} == {
        (s.get_system_full_label(), 'polynomial') for s in systems}
    assert metadata['reference_photometric_systems'] == [{
        'system': 'DR4_GaiaVega', 'file': 'filters/dr4_c5ppv200/GaiaVega.gaiaxpy_dr4.yaml'}]
    assert len(metadata['configuration_files']) == 3
    assert all('colour_eq_files' not in entry['file'] for entry in metadata['configuration_files'])
    assert metadata['error_correction']['status'] == 'disabled'
    assert_embedded_files(metadata)


@pytest.mark.parametrize('version,count', [('c5ppv200', 1), ('c5ppv221', 2), (None, 2)])
def test_requested_and_reference_gaia_versions_are_distinguished(anonymised_dr4_solution_id, version, count):
    output = _generate(input_frame(RELEASES.dr4), PhotometricSystem.DR4_Gaia_Vega,
                       _c5ppv_version=version, error_correction=True, save_file=False)
    metadata = output.attrs['gaiaxpy_metadata']
    requested = metadata['photometric_systems'][0]['file']
    reference = metadata['reference_photometric_systems'][0]['file']
    assert reference == 'filters/dr4_c5ppv200/GaiaVega.gaiaxpy_dr4.yaml'
    assert requested == (reference if version == 'c5ppv200' else 'filters/dr4/GaiaVega.gaiaxpy_dr4.yaml')
    assert len(metadata['configuration_files']) == count
    assert_embedded_files(metadata)


def test_unavailable_error_table_is_not_recorded_as_applied(anonymised_dr4_solution_id):
    output = generate(input_frame(RELEASES.dr4), PhotometricSystem.DR4_Euclid_VIS, error_correction=True,
                      save_file=False)
    correction = output.attrs['gaiaxpy_metadata']['error_correction']
    assert correction['requested'] is True
    assert correction['status'] == 'not_applied'
    assert correction['reason']
    assert correction['files'] == []
    assert correction['systems'] == []


def test_mixed_correctable_systems_only_record_applied_tables(anonymised_dr4_solution_id):
    output = generate(input_frame(RELEASES.dr4), [PhotometricSystem.DR4_SDSS, PhotometricSystem.DR4_Euclid_VIS],
                      error_correction=True, save_file=False)
    correction = output.attrs['gaiaxpy_metadata']['error_correction']
    assert correction['status'] == 'applied'
    assert [r['system'] for r in correction['systems']] == ['DR4_Sdss']
    assert [entry['file'] for entry in correction['files']] == [
        'correction_tables/dr4/DIOPS-1740-DR4_Sdss-correction-factors.csv']


@pytest.fixture
def additional_system_selection():
    remove_additional_systems()  # Clear any selection left by earlier tests, so this test starts clean.
    yield
    remove_additional_systems()  # Remove what this test loaded, so it doesn’t affect later tests.


@pytest.mark.parametrize('release', RELEASES)
def test_additional_filters_include_metadata_when_available(tmp_path, anonymised_dr4_solution_id, release,
                                                            additional_system_selection):
    filter_dir = tmp_path / 'filters'
    filter_dir.mkdir()
    if release == RELEASES.dr4:
        destination = filter_dir / 'Sdss.gaiaxpy_dr4_v1.yaml'
        copyfile(config_path / 'filters/dr4/Sdss.gaiaxpy_dr4.yaml', destination)
    else:
        destination = filter_dir / 'Sdss.gaiaXPy_dr3_v1.xml'
        source = input_files_path.parent / 'config/additional_filters/Sdss.gaiaXPy_dr3_v1.xml'
        copyfile(source, destination)
    systems = __load_additional_systems(str(filter_dir), str(tmp_path / 'systems.yaml'))
    system = systems[f'USER_{release.upper()}_Sdss_v1']
    output = generate(input_frame(release), system, save_file=False)
    metadata = output.attrs['gaiaxpy_metadata']
    assert metadata['configuration_files'] == [{
        'file': destination.name, 'external': True, 'metadata': read_config_metadata(destination)}]
    assert bool(metadata['configuration_files'][0]['metadata']) is (release == RELEASES.dr4)


def test_metadata_is_independent_between_calls():
    first = generate(input_frame(RELEASES.dr3), PhotometricSystem.DR3_SDSS, save_file=False)
    second = generate(input_frame(RELEASES.dr3), PhotometricSystem.DR3_SDSS, save_file=False)
    original = copy.deepcopy(second.attrs['gaiaxpy_metadata'])
    first.attrs['gaiaxpy_metadata']['configuration_files'][0]['metadata']['reference'] = 'edited'
    assert second.attrs['gaiaxpy_metadata'] == original
    assert_embedded_files(original)
