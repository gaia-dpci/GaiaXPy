import pandas as pd
import pytest

from gaiaxpy import PhotometricSystem
from gaiaxpy.config.paths import config_path
from gaiaxpy.core.config_dispatcher import Config, GeneratorDispatcher
from gaiaxpy.generator import generator as generator_module
from gaiaxpy.generator.generator import _generate, _select_c5ppv_version

C5PPV_SYSTEMS = ('GaiaAb', 'GaiaGaia', 'GaiaVega')


@pytest.fixture
def dr4_photsystem_config():
    return Config().get()['generator']['dr4']['photsystem']


@pytest.mark.parametrize('system_label', C5PPV_SYSTEMS)
def test_c5ppv221_resolves_to_default_dr4_filter(monkeypatch, dr4_photsystem_config, system_label):
    monkeypatch.setattr('gaiaxpy.core.config_dispatcher.isfile', lambda _: True)

    resolved = GeneratorDispatcher.build_photsystem_dr4(dr4_photsystem_config, systems=[system_label],
                                                        c5ppv_version='c5ppv221')

    assert resolved == config_path / 'filters' / 'dr4' / f'{system_label}.gaiaxpy_dr4.yaml'


@pytest.mark.parametrize('system_label', C5PPV_SYSTEMS)
def test_default_c5ppv_resolves_to_c5ppv221(monkeypatch, dr4_photsystem_config, system_label):
    monkeypatch.setattr('gaiaxpy.core.config_dispatcher.isfile', lambda _: True)

    resolved = GeneratorDispatcher.build_photsystem_dr4(dr4_photsystem_config, systems=[system_label])

    assert dr4_photsystem_config['default_c5ppv'] == 'c5ppv221'
    assert resolved == config_path / 'filters' / 'dr4' / f'{system_label}.gaiaxpy_dr4.yaml'


@pytest.mark.parametrize('system_label', C5PPV_SYSTEMS)
def test_c5ppv200_resolves_to_internal_filter_directory(monkeypatch, dr4_photsystem_config, system_label):
    monkeypatch.setattr('gaiaxpy.core.config_dispatcher.isfile', lambda _: True)

    resolved = GeneratorDispatcher.build_photsystem_dr4(dr4_photsystem_config, systems=[system_label],
                                                        c5ppv_version='c5ppv200')

    assert resolved == config_path / 'filters' / 'dr4_c5ppv200' / f'{system_label}.gaiaxpy_dr4.yaml'


def test_c5ppv_version_cannot_be_selected_for_other_system(monkeypatch, dr4_photsystem_config):
    monkeypatch.setattr('gaiaxpy.core.config_dispatcher.isfile', lambda _: True)

    with pytest.raises(ValueError, match='can only be selected'):
        GeneratorDispatcher.build_photsystem_dr4(dr4_photsystem_config, systems=['Sdss'], c5ppv_version='c5ppv200')


def test_invalid_c5ppv_version_is_rejected(monkeypatch, dr4_photsystem_config):
    monkeypatch.setattr('gaiaxpy.core.config_dispatcher.isfile', lambda _: True)

    with pytest.raises(ValueError, match='Unsupported C5PPV filter version'):
        GeneratorDispatcher.build_photsystem_dr4(dr4_photsystem_config, systems=['GaiaVega'], c5ppv_version='c5ppv999')


def test_c5ppv200_directory_is_not_inside_default_dr4_tree(dr4_photsystem_config):
    default_dir = (config_path / dr4_photsystem_config['path']).resolve()
    c5ppv200_dir = (config_path / dr4_photsystem_config['c5ppv200_path']).resolve()

    assert not c5ppv200_dir.is_relative_to(default_dir)
    assert set(dr4_photsystem_config['c5ppv_systems']) == set(C5PPV_SYSTEMS)


@pytest.mark.parametrize('system', [PhotometricSystem.DR4_Gaia_AB, PhotometricSystem.DR4_Gaia_GAIA,
                                    PhotometricSystem.DR4_Gaia_Vega])
def test_select_c5ppv_version_wraps_only_versioned_systems(monkeypatch, system):
    class FakeInternalSystem:
        phot_system_file = config_path / 'filters' / 'dr4_c5ppv200' / f'{system.get_system_label()}.gaiaxpy_dr4_v4.yaml'

    monkeypatch.setattr(generator_module, 'create_system', lambda *args, **kwargs: FakeInternalSystem())
    selected = _select_c5ppv_version([system], 'c5ppv200')

    assert len(selected) == 1
    assert selected[0].name == system.name
    assert selected[0].c5ppv_version == 'c5ppv200'
    assert selected[0].value.phot_system_file.parent.name == 'dr4_c5ppv200'


def test_select_c5ppv_version_leaves_other_systems_unchanged():
    system = PhotometricSystem.DR4_SDSS

    selected = _select_c5ppv_version([system], 'c5ppv200')

    assert selected == [system]


class _FakeInputReader:
    def __init__(self, *args, **kwargs):
        pass

    def read(self):
        return pd.DataFrame({'source_id': [1]}), 'csv', 'dr4'


class _FakePhotometryData:
    def __init__(self, data):
        self.data = data

    def save(self, *args, **kwargs):
        pass


def _patch_generate_pipeline(monkeypatch, *, has_poly=False):
    generator_calls = []
    reference_frames = []

    class FakeGenerator:
        def __init__(self, systems, **kwargs):
            self.systems = systems
            self.system_files = []
            self.standardisations = []
            generator_calls.append(systems)

        def generate(self, *args, **kwargs):
            return pd.DataFrame({'source_id': [1], 'marker': [len(generator_calls)]})

    class FakeErrorCorrector:
        def __init__(self, release):
            self.release = release

        @staticmethod
        def get_gaia_system():
            return PhotometricSystem.DR4_Gaia_Vega

        def apply_correction(self, photometry, **kwargs):
            reference_frames.append(kwargs['gaia_reference_photometry'])
            return photometry

    def fake_poly(photometry, **kwargs):
        reference_frames.append(kwargs['gaia_reference_photometry'])
        return photometry

    class FakeInternalSystem:
        pass

    monkeypatch.setattr(generator_module, 'create_system', lambda *args, **kwargs: FakeInternalSystem())
    monkeypatch.setattr(generator_module, 'InputReader', _FakeInputReader)
    monkeypatch.setattr(generator_module, 'MultiSyntheticPhotometryGenerator', FakeGenerator)
    monkeypatch.setattr(generator_module, 'ErrorCorrector', FakeErrorCorrector)
    monkeypatch.setattr(generator_module, 'PhotometryData', _FakePhotometryData)
    monkeypatch.setattr(generator_module, 'check_release_matches_data', lambda *args, **kwargs: 'dr4')
    monkeypatch.setattr(generator_module, '_apply_colour_equation', lambda df, **kwargs: df)
    monkeypatch.setattr(generator_module, 'any_system_has_polynomial_standardisation', lambda systems: has_poly)
    monkeypatch.setattr(generator_module, 'apply_poly_standardisation', fake_poly)
    monkeypatch.setattr(generator_module, '_cast', lambda df: df)
    monkeypatch.setattr(generator_module, 'build_generator_metadata', lambda *args, **kwargs: {})

    return generator_calls, reference_frames


def _selected_version(system):
    return getattr(system, 'c5ppv_version', None)


def test_requested_gaia_221_uses_gaia_200_for_polynomial_standardisation(monkeypatch):
    generator_calls, reference_frames = _patch_generate_pipeline(monkeypatch, has_poly=True)

    _generate(pd.DataFrame({'source_id': [1]}), PhotometricSystem.DR4_Gaia_Vega, _c5ppv_version='c5ppv221',
              save_file=False)

    assert len(generator_calls) == 2
    assert _selected_version(generator_calls[0][0]) == 'c5ppv221'
    assert _selected_version(generator_calls[1][0]) == 'c5ppv200'
    assert reference_frames[-1]['marker'].iloc[0] == 2


def test_requested_gaia_221_uses_gaia_200_for_error_correction(monkeypatch):
    generator_calls, reference_frames = _patch_generate_pipeline(monkeypatch, has_poly=False)

    _generate(pd.DataFrame({'source_id': [1]}), PhotometricSystem.DR4_Gaia_Vega, _c5ppv_version='c5ppv221',
              error_correction=True, save_file=False)

    assert len(generator_calls) == 2
    assert _selected_version(generator_calls[0][0]) == 'c5ppv221'
    assert _selected_version(generator_calls[1][0]) == 'c5ppv200'
    assert reference_frames[0]['marker'].iloc[0] == 2


def test_requested_gaia_200_is_reused_as_reference(monkeypatch):
    generator_calls, reference_frames = _patch_generate_pipeline(monkeypatch, has_poly=True)

    _generate(pd.DataFrame({'source_id': [1]}), PhotometricSystem.DR4_Gaia_Vega, _c5ppv_version='c5ppv200',
              error_correction=True, save_file=False)

    assert len(generator_calls) == 1
    assert _selected_version(generator_calls[0][0]) == 'c5ppv200'
    assert reference_frames
    assert all(frame['marker'].iloc[0] == 1 for frame in reference_frames)
