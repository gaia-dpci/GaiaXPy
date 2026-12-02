import gaiaxpy
from gaiaxpy import xp_epoch_spectra


def test_xp_epoch_spectra_is_available_as_subpackage():
    assert xp_epoch_spectra.EpochSpectrum is not None
    assert xp_epoch_spectra.SourceUpdate is not None


def test_epoch_spectra_helpers_are_exposed_from_gaiaxpy():
    assert gaiaxpy.evaluate_aij is xp_epoch_spectra.evaluate_aij
    assert gaiaxpy.load_epoch_spectra is xp_epoch_spectra.load_epoch_spectra
    assert gaiaxpy.load_calibration_libraries is xp_epoch_spectra.load_calibration_libraries
    assert gaiaxpy.write_calibration_libraries_hdf5 is xp_epoch_spectra.write_calibration_libraries_hdf5
