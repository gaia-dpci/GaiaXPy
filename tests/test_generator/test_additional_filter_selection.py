import importlib
from shutil import copyfile

import pandas.testing as pdt
import pytest
import yaml

from gaiaxpy import PhotometricSystem, generate, load_additional_systems, remove_additional_systems
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.photometric_system.config import load_config
from tests.files.continuous import dr3_with_missing_bp_csv_file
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


@pytest.mark.parametrize('release,extension', [(RELEASES.dr3, 'xml'),
                                               (RELEASES.dr4, 'yaml'),
                                               (RELEASES.dr4, 'yml')])
@pytest.mark.parametrize('as_string', [False, True], ids=['path', 'str'])
def test_single_metadata_free_file(release, extension, as_string, tmp_path):
    filters = tmp_path / 'filters'
    filters.mkdir()
    writer = _write_minimal_dr3_filter if release == RELEASES.dr3 else _write_minimal_dr4_filter
    source = writer(filters, system_name='UserCreated', extension=extension)
    # Explicit file selection must not load neighbouring filters.
    writer(filters, system_name='Neighbour', extension=extension)
    original = {p: p.read_bytes() for p in filters.iterdir()}
    selected = str(source) if as_string else source
    assert load_additional_systems(selected) is PhotometricSystem
    assert PhotometricSystem[f'USER_{release.upper()}_UserCreated_v1'].get_bands() == ['G']
    assert not hasattr(PhotometricSystem, f'USER_{release.upper()}_Neighbour_v1')
    assert {p: p.read_bytes() for p in filters.iterdir()} == original
    config = load_config(ps_module._CFG_FILE_PATH)
    assert config['file_records'] == [{'name': 'UserCreated', 'release': release, 'version': 'v1',
                                       'filename': source.name, 'path': str(source.resolve())}]
    assert config['filters_dir'] == str(filters.resolve())
    assert ps_module.get_current_filters_path() == str(source.resolve())


@pytest.mark.parametrize('as_string', [False, True], ids=['path', 'str'])
def test_recursive_directory_discovery_and_warnings(as_string, tmp_path, capsys):
    filters = tmp_path / 'filters'
    nested = filters / 'nested'
    nested.mkdir(parents=True)
    first = _write_minimal_dr3_filter(filters)
    second = _write_minimal_dr4_filter(nested)
    unrelated = filters / 'notes.txt'
    backup = nested / 'Backup.gaiaxpy_dr4_v1.yaml.bak'
    unrelated.write_text('not a filter')
    backup.write_text('not a filter either')
    load_additional_systems(str(filters) if as_string else filters)
    stderr = capsys.readouterr().err
    assert 'UserWarning: Ignoring files' in stderr
    assert str(unrelated.resolve()) in stderr
    assert str(backup.resolve()) in stderr
    assert PhotometricSystem.USER_DR3_TinyDr3_v1.get_bands() == ['G']
    assert PhotometricSystem.USER_DR4_TinyDr4_v1.get_bands() == ['G']
    records = load_config(ps_module._CFG_FILE_PATH)['file_records']
    assert {r['path'] for r in records} == {str(first.resolve()), str(second.resolve())}


@pytest.mark.parametrize('filename', ['notes.txt', 'Unknown.yaml', 'Bad.gaiaxpy_dr4_v1.yaml.bak',
                                      'Unsupported.gaiaxpy_dr4_v1.xml', 'Unsupported.gaiaxpy_dr3_v1.yaml',
                                      'Unsupported.gaiaxpy_dr5_v1.yaml'])
def test_invalid_explicit_file_is_rejected(filename, tmp_path):
    source = tmp_path / filename
    source.write_text('irrelevant content')
    with pytest.raises(ValueError, match='Unsupported additional-filter filename|DR3 XML.*DR4 YAML') as error:
        load_additional_systems(source)
    assert str(source) in str(error.value)
    assert not any(s.name.startswith('USER_') for s in PhotometricSystem)


@pytest.mark.parametrize('bad_input', ['', 'missing'])
def test_invalid_path_is_rejected(bad_input, tmp_path):
    path = '' if bad_input == '' else tmp_path / bad_input
    with pytest.raises(ValueError, match='file or directory'):
        load_additional_systems(path)


def test_prompt_accepts_an_individual_file(monkeypatch, tmp_path):
    source = _write_minimal_dr4_filter(tmp_path)
    monkeypatch.setattr('builtins.input', lambda _: str(source))
    load_additional_systems()
    assert PhotometricSystem.USER_DR4_TinyDr4_v1.get_bands() == ['G']


def test_nested_duplicate_reports_both_paths(tmp_path):
    filters = tmp_path / 'filters'
    nested = filters / 'nested'
    nested.mkdir(parents=True)
    first = _write_minimal_dr3_filter(filters)
    second = nested / first.name
    copyfile(first, second)
    with pytest.raises(ValueError, match='Duplicate additional-filter identity') as error:
        load_additional_systems(filters)
    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


@pytest.mark.parametrize('first_name,second_name', [('Example-Filter', 'Example_Filter'), ('JKC', 'Jkc')])
def test_identifier_or_column_label_collision_is_rejected(first_name, second_name, tmp_path):
    first_directory = tmp_path / 'first'
    second_directory = tmp_path / 'second'
    first_directory.mkdir()
    second_directory.mkdir()
    first = _write_minimal_dr3_filter(first_directory, system_name=first_name)
    second = _write_minimal_dr3_filter(second_directory, system_name=second_name)
    with pytest.raises(ValueError, match='collision') as error:
        load_additional_systems(tmp_path)
    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


def test_equivalent_version_labels_collide(tmp_path):
    first = _write_minimal_dr3_filter(tmp_path, version='1')
    second = _write_minimal_dr3_filter(tmp_path, version='v1')
    with pytest.raises(ValueError, match='identifier collision') as error:
        load_additional_systems(tmp_path)
    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


def test_unrelated_systems_with_different_versions(tmp_path):
    _write_minimal_dr3_filter(tmp_path, system_name='First', version='v1')
    _write_minimal_dr3_filter(tmp_path, system_name='Second', version='v2')
    load_additional_systems(tmp_path)
    assert PhotometricSystem.USER_DR3_First_v1.get_bands() == ['G']
    assert PhotometricSystem.USER_DR3_Second_v2.get_bands() == ['G']


@pytest.mark.parametrize('failure', ['duplicate', 'collision', 'malformed'])
def test_failed_selection_leaves_previous_generation_usable(failure, tmp_path):
    source = additional_filters_dir / 'Sdss.gaiaXPy_dr3_v1.xml'
    load_additional_systems(source)
    original = PhotometricSystem.USER_DR3_Sdss_v1
    expected = generate(dr3_with_missing_bp_csv_file, original, save_file=False)
    saved_config = load_config(ps_module._CFG_FILE_PATH)
    failed = tmp_path / 'failed'
    failed.mkdir()
    if failure == 'duplicate':
        source = _write_minimal_dr3_filter(failed)
        nested = failed / 'nested'
        nested.mkdir()
        copyfile(source, nested / source.name)
        error_type = ValueError
    elif failure == 'collision':
        _write_minimal_dr3_filter(failed, system_name='Same-Name')
        _write_minimal_dr3_filter(failed, system_name='Same_Name')
        error_type = ValueError
    else:
        _write_minimal_dr3_filter(failed)
        (failed / 'Broken.gaiaxpy_dr4_v1.yaml').write_text('config: [broken')
        error_type = yaml.YAMLError
    with pytest.raises(error_type):
        load_additional_systems(failed)
    assert PhotometricSystem.USER_DR3_Sdss_v1 is original
    assert load_config(ps_module._CFG_FILE_PATH) == saved_config
    pdt.assert_frame_equal(generate(dr3_with_missing_bp_csv_file, PhotometricSystem.USER_DR3_Sdss_v1,
                                    save_file=False), expected)
    assert not list(tmp_path.glob('gaiaxpy-systems-*'))


def test_successive_file_loads_replace_the_selection_and_removal_still_works(tmp_path):
    first = _write_minimal_dr3_filter(tmp_path)
    second = _write_minimal_dr4_filter(tmp_path)
    load_additional_systems(first)
    load_additional_systems(second)
    assert not hasattr(PhotometricSystem, 'USER_DR3_TinyDr3_v1')
    assert 'USER_DR4_TinyDr4_v1' in dir(PhotometricSystem)
    assert 'USER_DR3_TinyDr3_v1' not in PhotometricSystem.get_available_systems()
    assert remove_additional_systems() is PhotometricSystem
    assert not any(s.name.startswith('USER_') for s in PhotometricSystem)


def test_legacy_downloaded_xml_generates_the_same_photometry(tmp_path):
    source = additional_filters_dir / 'Sdss.gaiaXPy_dr3_v1.xml'
    expected_bytes = source.read_bytes()
    load_additional_systems(source)
    from_file = generate(dr3_with_missing_bp_csv_file, PhotometricSystem.USER_DR3_Sdss_v1, save_file=False)
    load_additional_systems(additional_filters_dir)
    from_directory = generate(dr3_with_missing_bp_csv_file, PhotometricSystem.USER_DR3_Sdss_v1, save_file=False)
    pdt.assert_frame_equal(from_file, from_directory)
    assert source.read_bytes() == expected_bytes


def test_case_insensitive_file_conventions(tmp_path):
    source = _write_minimal_dr4_filter(tmp_path)
    uppercase = source.with_name('Custom.GaiaXPy_DR4_v1.YML')
    source.rename(uppercase)
    load_additional_systems(uppercase)
    assert PhotometricSystem.USER_DR4_Custom_v1.get_bands() == ['G']


def test_empty_directory_selection_does_not_replace_previous_systems(tmp_path, capsys):
    load_additional_systems(additional_filters_dir / 'Sdss.gaiaXPy_dr3_v1.xml')
    original = PhotometricSystem.USER_DR3_Sdss_v1
    empty = tmp_path / 'empty'
    empty.mkdir()
    unrelated = empty / 'notes.txt'
    unrelated.write_text('not a filter')
    with pytest.raises(ValueError, match='No filter files'):
        load_additional_systems(empty)
    stderr = capsys.readouterr().err
    assert 'UserWarning: Ignoring files' in stderr
    assert str(unrelated.resolve()) in stderr
    assert PhotometricSystem.USER_DR3_Sdss_v1 is original
