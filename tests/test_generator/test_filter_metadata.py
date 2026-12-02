import importlib
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from gaiaxpy import PhotometricSystem, generate, load_additional_systems, remove_additional_systems
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.config_metadata import read_config_metadata, validate_config_metadata
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import collect_config_metadata
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.generator.generator import _PhotometricSystemWithC5ppvVersion
from gaiaxpy.output.metadata import read_output_metadata
from gaiaxpy.photometric_system.photometric_system import create_system
from tests.files.continuous import dr4_mean_spectra_parquet_file
from tests.test_generator.test_load_additional_systems import _write_minimal_dr3_filter, _write_minimal_dr4_filter

ps_module = importlib.import_module('gaiaxpy.photometric_system.photometric_system')
internal_module = importlib.import_module('gaiaxpy.photometric_system.internal_photometric_system')


@pytest.fixture(autouse=True)
def isolated_selection(tmp_path, monkeypatch):
    remove_additional_systems()
    monkeypatch.setattr(ps_module, '_CFG_FILE_PATH', str(tmp_path / 'selection.yaml'))
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    yield
    remove_additional_systems()


def _with_metadata(path, metadata):
    content = yaml.safe_load(path.read_text())
    content['gaiaxpy_metadata'] = metadata
    path.write_text(yaml.safe_dump(content))
    return path


@pytest.mark.parametrize('system', [PhotometricSystem.DR3_WFIRST, PhotometricSystem.DR4_SDSS])
def test_builtin_version_comes_from_selected_file(system):
    metadata = read_config_metadata(system.value.get_system_file())
    assert system.get_version() == metadata['version']
    assert system.get_metadata() == metadata
    assert system.value.version_source == 'metadata'


def test_builtin_without_metadata_does_not_substitute_package_version(monkeypatch):
    monkeypatch.setattr(internal_module, 'read_config_metadata', lambda _: {})
    system = create_system('Sdss', is_builtin=True, release=RELEASES.dr4)
    assert system.version is None
    assert system.version_source is None
    assert system.get_metadata() == {}


@pytest.mark.parametrize('filename_version, metadata_version', [('v1', '1'), ('1', 'v1'),
                                                                ('v2-beta', '2-beta'), ('custom-A', 'custom-A')])
def test_equivalent_versions_and_minimal_metadata(tmp_path, filename_version, metadata_version):
    path = _with_metadata(_write_minimal_dr4_filter(tmp_path, version=filename_version),
                          {'version': metadata_version})
    before = path.read_bytes()
    load_additional_systems(path)
    system = next(s for s in PhotometricSystem if s.name.startswith('USER_'))
    assert system.get_version() == metadata_version
    assert system.value.version_source == 'metadata'
    assert system.get_metadata() == {'version': metadata_version}
    assert collect_config_metadata([path])[0]['metadata'] == {'version': metadata_version}
    assert path.read_bytes() == before


@pytest.mark.parametrize('writer, name', [(_write_minimal_dr3_filter, 'USER_DR3_TinyDr3_v7'),
                                          (_write_minimal_dr4_filter, 'USER_DR4_TinyDr4_v7')])
def test_legacy_files_use_filename_version(tmp_path, writer, name):
    path = writer(tmp_path, version='v7')
    before = path.read_bytes()
    load_additional_systems(path)
    system = PhotometricSystem[name]
    assert system.get_version() == 'v7'
    assert system.value.version_source == 'filename'
    assert system.get_metadata() == {}
    assert path.read_bytes() == before


def test_each_selected_file_preserves_its_own_optional_metadata(tmp_path):
    expected = []
    for version in ('1', '2'):
        metadata = {'version': version, 'data_release': RELEASES.dr4, 'description': 'User configuration',
                    'reference': 'User supplied reference', 'custom': {'passbands': ['G']}}
        _with_metadata(_write_minimal_dr4_filter(tmp_path, version=f'v{version}'), metadata)
        expected.append(deepcopy(metadata))
    load_additional_systems(tmp_path)
    for version, metadata in zip(('1', '2'), expected, strict=True):
        system = PhotometricSystem[f'USER_DR4_TinyDr4_v{version}']
        assert system.get_version() == version
        assert system.get_metadata() == metadata
        changed = system.get_metadata()
        changed['custom']['passbands'].append(BANDS.bp.upper())
        assert system.get_metadata() == metadata


@pytest.mark.parametrize('metadata, error', [
    ({'version': '2'}, 'metadata version.*conflicts with filename'),
    ({'version': '1.0'}, 'metadata version.*conflicts with filename'),
    ({'version': 'V1'}, 'metadata version.*conflicts with filename'),
    ({'version': '1', 'data_release': RELEASES.dr3}, 'data_release.*conflicts'),
    ({'version': 1}, "'version'.*non-empty string"),
    ({'description': 'No version'}, "'version'.*non-empty string"),
    ({'version': '1', 'reference': 3}, 'reference.*non-empty string'),
    ({'version': '1', 'schema_version': True}, 'schema_version'),
    ({'version': '1', 'changes': 'history'}, 'changes.*list'),
    ({'version': '1', 'custom': float('nan')}, 'finite numbers'),
    ({}, "'version'.*non-empty string"),
    (None, 'dictionary'),
])
@pytest.mark.parametrize('directory', [False, True], ids=['file', 'directory'])
def test_invalid_metadata_does_not_replace_selection(tmp_path, metadata, error, directory):
    old = _write_minimal_dr3_filter(tmp_path)
    load_additional_systems(old)
    previous = PhotometricSystem.USER_DR3_TinyDr3_v1
    config_bytes = Path(ps_module._CFG_FILE_PATH).read_bytes()
    selected = tmp_path / 'new'
    selected.mkdir()
    _write_minimal_dr4_filter(selected, system_name='Valid')
    invalid = _with_metadata(_write_minimal_dr4_filter(selected), metadata)
    before = invalid.read_bytes()
    with pytest.raises(ValueError, match=error) as caught:
        load_additional_systems(selected if directory else invalid)
    assert invalid.name in str(caught.value)
    assert PhotometricSystem.USER_DR3_TinyDr3_v1 is previous
    assert previous.get_bands() == ['G']
    assert not hasattr(PhotometricSystem, 'USER_DR4_Valid_v1')
    assert Path(ps_module._CFG_FILE_PATH).read_bytes() == config_bytes
    assert invalid.read_bytes() == before


def test_minimal_metadata_does_not_relax_packaged_schema(tmp_path):
    path = tmp_path / 'Example.gaiaxpy_dr4.yaml'
    path.write_text('gaiaxpy_metadata:\n  version: "1"\n')
    with pytest.raises(ValueError, match='schema_version'):
        read_config_metadata(path)
    with pytest.raises(ValueError, match='schema_version'):
        validate_config_metadata({'version': '1'})


@pytest.mark.parametrize('c5ppv_version', ['c5ppv200', 'c5ppv221'])
def test_c5ppv_view_reports_metadata_from_selected_file(monkeypatch, c5ppv_version):
    real_read = internal_module.read_config_metadata

    def read_selected(path):
        metadata = real_read(path)
        # Distinguish these assets even if their embedded versions currently agree.
        metadata['version'] = 'older' if Path(path).parent.name == 'dr4_c5ppv200' else 'newer'
        return metadata

    monkeypatch.setattr(internal_module, 'read_config_metadata', read_selected)
    system = _PhotometricSystemWithC5ppvVersion(PhotometricSystem.DR4_Gaia_GAIA, c5ppv_version)
    expected = 'older' if c5ppv_version == 'c5ppv200' else 'newer'
    assert system.get_version() == expected
    assert system.get_metadata()['version'] == expected


@pytest.mark.parametrize('output_format', ['csv', 'ecsv', 'fits', 'xml', 'parquet', 'avro'])
def test_optional_metadata_survives_generation_and_saved_output(tmp_path, anonymised_dr4_solution_id,
                                                                output_format):
    source = config_path / 'filters/dr4/Sdss.gaiaxpy_dr4.yaml'
    path = tmp_path / 'Example.gaiaxpy_dr4_v7.yaml'
    path.write_bytes(source.read_bytes())
    metadata = {'version': '7', 'reference': 'User reference', 'custom': {'origin': 'user'}}
    _with_metadata(path, metadata)
    before = path.read_bytes()
    load_additional_systems(path)
    result = generate(dr4_mean_spectra_parquet_file, PhotometricSystem.USER_DR4_Example_v7,
                      output_path=tmp_path, output_file='photometry', output_format=output_format,
                      release=RELEASES.dr4, input_correction=False, disable_info=True)
    for report in (result.attrs['gaiaxpy_metadata'], read_output_metadata(tmp_path / f'photometry.{output_format}')):
        record = next(r for r in report['configuration_files'] if r['file'] == path.name)
        assert record['metadata'] == metadata
        assert report['gaiaxpy_version'] != metadata['version']
    assert path.read_bytes() == before
