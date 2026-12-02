import json

import h5py
import numpy as np
import pytest

from gaiaxpy.core.config_metadata import METADATA_KEY, read_config_metadata


@pytest.fixture
def metadata():
    return {'schema_version': 1, 'version': '1', 'component_type': 'calibration_library', 'data_release': 'dr4',
            'original_filename': 'xp_epoch_calibration_dr4.h5',
            'description': 'BP/RP calibration libraries. Unicode α é; symbols & < >; "quotes".',
            'changes': [{'version': '1', 'description': 'Initial version registration.'}]}


@pytest.fixture
def hdf5_path(tmp_path):
    path = tmp_path / 'calibration file.h5'
    with h5py.File(path, 'w') as file:
        file.attrs['existing'] = 'Preserve this attribute.'
        dataset = file.create_dataset('BP/calibrations/parameters', data=np.arange(24.).reshape(4, 6),
                                      compression='gzip', chunks=(2, 6))
        dataset.attrs['unit'] = 'test'
        file['BP'].attrs['band'] = 'bp'
        file.create_dataset('RP/instrument_model/knots', data=np.array([0., 0.5, 1.]))
    return path


def assert_calibration_data_unchanged(path):
    with h5py.File(path, 'r') as file:
        assert set(file) == {'BP', 'RP'}
        assert file.attrs['existing'] == 'Preserve this attribute.'
        dataset = file['BP/calibrations/parameters']
        np.testing.assert_array_equal(dataset[:], np.arange(24.).reshape(4, 6))
        assert dataset.dtype == np.dtype('float64')
        assert dataset.shape == (4, 6)
        assert dataset.chunks == (2, 6)
        assert dataset.compression == 'gzip'
        assert dict(dataset.attrs) == {'unit': 'test'}
        assert dict(file['BP'].attrs) == {'band': 'bp'}
        np.testing.assert_array_equal(file['RP/instrument_model/knots'][:], [0., 0.5, 1.])


def test_legacy_file_returns_empty_metadata(hdf5_path, monkeypatch):
    assert read_config_metadata(hdf5_path) == {}
    assert_calibration_data_unchanged(hdf5_path)

    def unexpected_read(*args, **kwargs):
        raise AssertionError('Reading metadata must not load any calibration datasets.')

    monkeypatch.setattr(h5py.Dataset, '__getitem__', unexpected_read)
    assert read_config_metadata(hdf5_path) == {}


def test_reads_fixed_length_bytes_and_returns_independent_dict(hdf5_path, metadata):
    with h5py.File(hdf5_path, 'r+') as file:
        file.attrs[METADATA_KEY] = np.bytes_(json.dumps(metadata))
    first = read_config_metadata(hdf5_path)
    first['changes'][0]['description'] = 'Changed locally.'
    assert read_config_metadata(hdf5_path) == metadata


@pytest.mark.parametrize('value', ['{broken', 'null', '[]', '{}', 42, np.array(['{}', '{}'], dtype='S2')])
def test_malformed_metadata_raises_instead_of_looking_absent(hdf5_path, value):
    with h5py.File(hdf5_path, 'r+') as file:
        file.attrs[METADATA_KEY] = value
    with pytest.raises(ValueError):
        read_config_metadata(hdf5_path)
