from pathlib import Path
from shutil import copyfile

import pytest

from gaiaxpy import load_additional_systems, remove_additional_systems
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.generic_variables import RELEASES


@pytest.fixture(autouse=True)
def remove_systems():
    yield
    remove_additional_systems()


def test_additional_c04_systems(tmp_path):
    builtin_dir = config_path / 'filters' / 'dr4'
    builtin_files = sorted(builtin_dir.glob('*.gaiaxpy_dr4.yaml'))
    assert builtin_files

    expected_names = set()
    for source in builtin_files:
        system_name = source.name.removesuffix('.gaiaxpy_dr4.yaml')
        destination = tmp_path / f'{system_name}.gaiaxpy_dr4_v1.yaml'
        copyfile(source, destination)
        expected_names.add(f'USER_DR4_{system_name}_v1')

    photometric_systems = load_additional_systems(tmp_path)
    additional_systems = [system for system in photometric_systems if
                          system.value.get_system_external_name().startswith('USER_DR4_')]

    assert {system.value.get_system_external_name() for system in additional_systems} == expected_names

    for system in additional_systems:
        assert system.value.get_release() == RELEASES.dr4
        filter_path = Path(system.value.phot_system_file)
        assert filter_path.resolve().parent == tmp_path.resolve()
        assert filter_path.name == f'{system.value.name}.gaiaxpy_dr4_v1.yaml'
