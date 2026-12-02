from pathlib import Path

import h5py
import pytest

from gaiaxpy.xp_epoch_spectra.calibration.loader import load_calibration_libraries


def test_loads_hdf5_lazily(mocker, tmp_path: Path) -> None:
    path = tmp_path / 'calibrations.h5'
    with h5py.File(path, 'w'):
        pass
    expected = object()
    loader = mocker.patch(
        'gaiaxpy.xp_epoch_spectra.calibration.loader._load_lazy_calibration_libraries',
        return_value=expected,
    )

    assert load_calibration_libraries(path) is expected
    loader.assert_called_once_with(path)


def test_loads_gbin(mocker, tmp_path: Path) -> None:
    path = tmp_path / 'calibrations.gbin'
    path.write_bytes(b'not-hdf5')
    expected = object()
    loader = mocker.patch(
        'gaiaxpy.xp_epoch_spectra.calibration.loader._load_gbin_calibration_libraries',
        return_value=expected,
    )

    assert load_calibration_libraries(path) is expected
    loader.assert_called_once_with(path)


def test_rejects_hdf5_with_gbin_extension(tmp_path: Path) -> None:
    path = tmp_path / 'calibrations.gbin'
    with h5py.File(path, 'w'):
        pass

    with pytest.raises(ValueError, match='Expected a GBIN calibration library'):
        load_calibration_libraries(path)


def test_rejects_non_hdf5_with_hdf5_extension(tmp_path: Path) -> None:
    path = tmp_path / 'calibrations.h5'
    path.write_bytes(b'not-hdf5')

    with pytest.raises(ValueError, match='Expected an HDF5 calibration library'):
        load_calibration_libraries(path)


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / 'calibrations.dat'
    path.write_bytes(b'unknown')

    with pytest.raises(ValueError, match='Unsupported calibration library format'):
        load_calibration_libraries(path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='Calibration library file not found'):
        load_calibration_libraries(tmp_path / 'missing.h5')
