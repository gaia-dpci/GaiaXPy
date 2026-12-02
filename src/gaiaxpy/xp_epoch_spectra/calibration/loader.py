"""Select the HDF5 or GBIN reader for a calibration-library file."""
from __future__ import annotations

from pathlib import Path

import h5py

from gaiaxpy.xp_epoch_spectra.calibration.calibration_library import CalibrationSource
from gaiaxpy.xp_epoch_spectra.calibration.gbin_loader import \
    _load_calibration_libraries as _load_gbin_calibration_libraries
from gaiaxpy.xp_epoch_spectra.calibration.lazy_calibration_library import _load_lazy_calibration_libraries
from gaiaxpy.xp_epoch_spectra.satellite import XpType

_HDF5_SUFFIXES = {'.h5', '.hdf5'}
_GBIN_SUFFIX = '.gbin'


def load_calibration_libraries(path: str | Path) -> dict[XpType, CalibrationSource]:
    """Load the instrument calibration libraries from a supported calibration file.

    HDF5 calibration files are opened lazily. GBIN calibration files are loaded
    eagerly and require the private ``GbinReader`` package. GBIN support is only
    for internal use.

    Args:
        path (str or pathlib.Path): Existing '.h5', '.hdf5' or '.gbin' file.
            Extension matching ignores case. HDF5 signatures are checked before
            selecting a reader.

    Returns:
        dict[XpType, CalibrationSource]: A library for each stored photometer.
        HDF5 libraries read parameter rows on demand and retain open file handles;
        close each library when finished. GBIN libraries are loaded into memory.

    Raises:
        FileNotFoundError: path is not an existing file.
        ValueError: The extension is unsupported, an HDF5 extension has non-HDF5
            contents, or a GBIN extension contains HDF5 data.
        ImportError: GBIN input requires GbinReader and it is unavailable.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Calibration library file not found: {path}')

    suffix = path.suffix.lower()
    is_hdf5 = h5py.is_hdf5(path)

    if suffix in _HDF5_SUFFIXES:
        if not is_hdf5:
            raise ValueError(f'Expected an HDF5 calibration library from extension {suffix!r}, but {path} is not HDF5.')
        return _load_lazy_calibration_libraries(path)

    if suffix == _GBIN_SUFFIX:
        if is_hdf5:
            raise ValueError(f'Expected a GBIN calibration library from extension {suffix!r}, but {path} is HDF5.')
        return _load_gbin_calibration_libraries(path)

    if is_hdf5:
        raise ValueError(
            f'{path} contains HDF5 data but has unsupported extension {suffix!r}; '
            f'expected one of {sorted(_HDF5_SUFFIXES)}.'
        )

    raise ValueError(
        f'Unsupported calibration library format for {path}; '
        f'expected an HDF5 ({", ".join(sorted(_HDF5_SUFFIXES))}) or GBIN ({_GBIN_SUFFIX}) file.'
    )
