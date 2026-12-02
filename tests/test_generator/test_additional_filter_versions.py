import importlib
import pickle
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import yaml

from gaiaxpy import PhotometricSystem, generate, load_additional_systems, remove_additional_systems
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.output.metadata import read_output_metadata
from tests.files.continuous import dr3_with_missing_bp_csv_file, dr4_mean_spectra_parquet_file
from tests.files.generator import additional_filters_dir
from tests.test_generator.test_load_additional_systems import _write_minimal_dr3_filter, _write_minimal_dr4_filter

ps_module = importlib.import_module('gaiaxpy.photometric_system.photometric_system')


@pytest.fixture(autouse=True)
def isolated_selection(tmp_path, monkeypatch):
    remove_additional_systems()
    monkeypatch.setattr(ps_module, '_CFG_FILE_PATH', str(tmp_path / 'selection.yaml'))
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    yield
    remove_additional_systems()


@pytest.fixture(params=list(RELEASES))
def version_pair(request, tmp_path, anonymised_dr4_solution_id):
    release = request.param
    directory = tmp_path / 'filters'
    directory.mkdir()
    extension = 'xml' if release == RELEASES.dr3 else 'yaml'
    source = (additional_filters_dir / 'Sdss.gaiaXPy_dr3_v1.xml' if release == RELEASES.dr3
              else config_path / 'filters/dr4/Sdss.gaiaxpy_dr4.yaml')
    first = directory / f'Example.gaiaxpy_{release}_v1.{extension}'
    nested = directory / 'nested'
    nested.mkdir()
    second = nested / f'Example.gaiaxpy_{release}_v2.{extension}'
    copyfile(source, first)
    if release == RELEASES.dr4:
        content = yaml.safe_load(source.read_text())
        content.pop('gaiaxpy_metadata', None)
        first.write_text(yaml.safe_dump(content))
        content['config']['zeropoints'] = [value + 0.25 for value in content['config']['zeropoints']]
        second.write_text(yaml.safe_dump(content))
    else:
        tree = ElementTree.parse(source)
        for element in tree.getroot().iter():
            if element.tag.split('}')[-1] == 'zeropoints':
                for value in element:
                    value.text = str(float(value.text) + 0.25)
        tree.write(second, encoding='unicode')
    input_data = dr3_with_missing_bp_csv_file if release == RELEASES.dr3 else dr4_mean_spectra_parquet_file
    return release, directory, first, second, input_data


def test_two_versions_use_their_own_files_and_distinct_columns(version_pair):
    release, directory, first, second, input_data = version_pair
    before = {path: path.read_bytes() for path in (first, second)}
    load_additional_systems(directory)
    systems = [PhotometricSystem[f'USER_{release.upper()}_Example_v{version}'] for version in (1, 2)]
    assert [Path(s.value.get_system_file()) for s in systems] == [first, second]
    combined = generate(input_data, systems, save_file=False, input_correction=False,
                        disable_info=True, release=release)
    assert combined.columns.is_unique
    for version, system in enumerate(systems, start=1):
        separate = generate(input_data, system, save_file=False, input_correction=False,
                            disable_info=True, release=release)
        pdt.assert_frame_equal(combined[separate.columns], separate)
        assert system.get_system_full_label() == f'USER_{release.upper()}_Example_v{version}'
        assert system.get_version() == f'v{version}'
    for band in systems[0].get_bands():
        np.testing.assert_allclose(combined[f'USER_{release.upper()}_Example_v2_mag_{band}'],
                                   combined[f'USER_{release.upper()}_Example_v1_mag_{band}'] + 0.25,
                                   equal_nan=True)
    assert {path: path.read_bytes() for path in (first, second)} == before


@pytest.mark.parametrize('multiple', [False, True])
def test_no_unversioned_aliases_even_with_one_version(multiple, tmp_path):
    source = _write_minimal_dr4_filter(tmp_path)
    if multiple:
        _write_minimal_dr4_filter(tmp_path, version='v2')
    load_additional_systems(tmp_path if multiple else source)
    assert not hasattr(PhotometricSystem, 'USER_DR4_TinyDr4')
    assert 'USER_DR4_TinyDr4' not in dir(PhotometricSystem)
    assert 'USER_DR4_TinyDr4' not in PhotometricSystem.__members__
    with pytest.raises(KeyError):
        _ = PhotometricSystem['USER_DR4_TinyDr4']
    assert PhotometricSystem.USER_DR4_TinyDr4_v1.get_bands() == ['G']


def test_same_name_across_releases_and_unrelated_versions(tmp_path):
    _write_minimal_dr3_filter(tmp_path, system_name='Example', version='v1')
    _write_minimal_dr3_filter(tmp_path, system_name='Other', version='v7')
    _write_minimal_dr4_filter(tmp_path, system_name='Example', version='v2')
    load_additional_systems(tmp_path)
    names = {s.name for s in PhotometricSystem if s.name.startswith('USER_')}
    assert names == {'USER_DR3_Example_v1', 'USER_DR3_Other_v7', 'USER_DR4_Example_v2'}


def test_numeric_versions_and_hyphens_form_valid_public_names(tmp_path):
    _write_minimal_dr4_filter(tmp_path, system_name='Example-System', version='1')
    _write_minimal_dr4_filter(tmp_path, system_name='Example-System', version='v2-beta')
    load_additional_systems(tmp_path)
    assert PhotometricSystem.USER_DR4_Example_System_v1.get_system_full_label() == 'USER_DR4_Example_System_v1'
    assert PhotometricSystem.USER_DR4_Example_System_v2_beta.get_system_full_label() == 'USER_DR4_Example_System_v2_beta'


def test_discovery_pickle_and_removal_of_multiple_versions(tmp_path):
    _write_minimal_dr4_filter(tmp_path, version='v1')
    _write_minimal_dr4_filter(tmp_path, version='v2')
    builtin = PhotometricSystem.DR4_SDSS
    load_additional_systems(tmp_path)
    retained = PhotometricSystem.USER_DR4_TinyDr4_v1
    for name in ('USER_DR4_TinyDr4_v1', 'USER_DR4_TinyDr4_v2'):
        assert name in dir(PhotometricSystem)
        assert name in PhotometricSystem.get_available_systems()
        assert pickle.loads(pickle.dumps(PhotometricSystem[name])) is PhotometricSystem[name]
    remove_additional_systems()
    assert PhotometricSystem.DR4_SDSS is builtin
    assert not any(name.startswith('USER_') for name in dir(PhotometricSystem))
    restored = pickle.loads(pickle.dumps(retained))
    assert restored not in PhotometricSystem
    assert not isinstance(restored, PhotometricSystem)


def test_versioned_dr3_standardised_system_keeps_flux_bias(tmp_path):
    filters = tmp_path / 'filters'
    filters.mkdir()
    source = additional_filters_dir / 'Panstarrs1Std.gaiaXPy_dr3_v1.xml'
    for version in ('v1', 'v2'):
        copyfile(source, filters / f'ExampleStd.gaiaxpy_dr3_{version}.xml')
    load_additional_systems(filters)
    systems = [PhotometricSystem.USER_DR3_ExampleStd_v1, PhotometricSystem.USER_DR3_ExampleStd_v2]
    assert all(s.value.__class__.__name__ == 'StandardisedPhotometricSystem' for s in systems)
    output = generate(dr3_with_missing_bp_csv_file, systems + [PhotometricSystem.DR3_PanSTARRS1_Std],
                      save_file=False, disable_info=True)
    for version in ('v1', 'v2'):
        for column in output:
            if column.startswith('DR3_Panstarrs1Std_'):
                equivalent = column.replace('DR3_Panstarrs1Std_', f'USER_DR3_ExampleStd_{version}_')
                np.testing.assert_allclose(output[equivalent], output[column], equal_nan=True)
    records = output.attrs['gaiaxpy_metadata']['standardisation']
    assert {r['system'] for r in records if r['system'].startswith('USER_')} == {
        'USER_DR3_ExampleStd_v1', 'USER_DR3_ExampleStd_v2'}


@pytest.mark.parametrize('output_format', ['csv', 'ecsv', 'fits', 'xml', 'parquet', 'avro'])
def test_saved_outputs_keep_both_versioned_columns(version_pair, output_format, tmp_path):
    release, directory, _, _, input_data = version_pair
    load_additional_systems(directory)
    systems = [PhotometricSystem[f'USER_{release.upper()}_Example_v{version}'] for version in (1, 2)]
    output = generate(input_data, systems, output_path=tmp_path, output_file='photometry',
                      output_format=output_format, input_correction=False, disable_info=True, release=release)
    destination = tmp_path / f'photometry.{output_format}'
    assert destination.is_file()
    metadata = read_output_metadata(destination)
    assert {s['system'] for s in metadata['photometric_systems']} == {s.get_system_full_label() for s in systems}
    if output_format == 'csv':
        assert list(pd.read_csv(destination, comment='#').columns) == list(output.columns)
    elif output_format == 'parquet':
        assert list(pd.read_parquet(destination).columns) == list(output.columns)


def test_dr4_polynomial_standardisation_applies_to_each_version(tmp_path, anonymised_dr4_solution_id):
    filters = tmp_path / 'filters'
    filters.mkdir()
    source = config_path / 'filters/dr4/SdssStd.gaiaxpy_dr4.yaml'
    for version in ('v1', 'v2'):
        content = yaml.safe_load(source.read_text())
        content.pop('gaiaxpy_metadata', None)
        (filters / f'ExampleStd.gaiaxpy_dr4_{version}.yaml').write_text(yaml.safe_dump(content))
    load_additional_systems(filters)
    systems = [PhotometricSystem.USER_DR4_ExampleStd_v1, PhotometricSystem.USER_DR4_ExampleStd_v2]
    output = generate(dr4_mean_spectra_parquet_file, systems + [PhotometricSystem.DR4_SDSS_Std],
                      save_file=False, disable_info=True, input_correction=False, release='dr4')
    for version in ('v1', 'v2'):
        for column in output:
            if column.startswith('DR4_SdssStd_'):
                equivalent = column.replace('DR4_SdssStd_', f'USER_DR4_ExampleStd_{version}_')
                np.testing.assert_allclose(output[equivalent].to_numpy(dtype=float, na_value=np.nan),
                                           output[column].to_numpy(dtype=float, na_value=np.nan), equal_nan=True)
    records = output.attrs['gaiaxpy_metadata']['standardisation']
    assert {r['system'] for r in records if r['method'] == 'polynomial'} >= {
        'USER_DR4_ExampleStd_v1', 'USER_DR4_ExampleStd_v2'}


def test_version_suffix_does_not_change_standardisation_class(tmp_path):
    _write_minimal_dr4_filter(tmp_path, system_name='Regular', version='v1-Std')
    _write_minimal_dr4_filter(tmp_path, system_name='ExampleStd', version='v2')
    load_additional_systems(tmp_path)
    assert PhotometricSystem.USER_DR4_Regular_v1_Std.value.__class__.__name__ == 'RegularPhotometricSystem'
    assert PhotometricSystem.USER_DR4_ExampleStd_v2.value.__class__.__name__ == 'StandardisedPhotometricSystem'


@pytest.mark.parametrize('version', ['v2-flux-beta', 'v2-mag-beta', 'v2-flux-error-beta', 'v2-within-range-beta'])
def test_version_labels_containing_quantity_words(version_pair, tmp_path, version):
    from gaiaxpy.core.generic_functions import extract_systems_from_data

    release, directory, _, second, input_data = version_pair
    renamed = second.with_name(second.name.replace('_v2.', f'_{version}.'))
    second.rename(renamed)
    load_additional_systems(directory)
    system = PhotometricSystem[f"USER_{release.upper()}_Example_{version.replace('-', '_')}"]
    output = generate(input_data, system, output_path=tmp_path, output_file='quantities',
                      output_format='ecsv', release=release, input_correction=False, disable_info=True)
    assert extract_systems_from_data(output, release) == [system.get_system_full_label()]
