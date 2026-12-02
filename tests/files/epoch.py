"""
Tracked DR4 epoch-spectrum test data.
Private GBIN/calibration data and identifiers intentionally do not live here.
"""
from gaiaxpy.config.paths import config_path
from tests.files.paths import input_files_path, solution_path

EPOCH_INPUT = input_files_path / 'dr4_spectra' / 'xp_epoch_spectra'
EPOCH_SOLUTION = solution_path / 'xp_epoch_spectra_solution'
CALIBRATION_DIR = config_path / 'calibrations'

EPOCH_CSV = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW.csv'
EPOCH_GBIN = EPOCH_INPUT / 'PartCalSpecFovTransitSso_000.gbin'
CALIBRATION_HDF5 = CALIBRATION_DIR / 'xp_epoch_calibration_dr4.h5'
EPOCH_ECSV = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW.ecsv'
EPOCH_FITS = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW.fits'
EPOCH_XML_PLAIN = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW_plain.xml'
EPOCH_XML_BINARY = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW_binary.xml'
EPOCH_PARQUET = EPOCH_INPUT / 'EPOCH_SPECTRUM_XP_RAW.parquet'

ARCHIVE_EPOCH_SPECTRA_FILES = [
    EPOCH_CSV,
    EPOCH_ECSV,
    EPOCH_FITS,
    EPOCH_XML_PLAIN,
    EPOCH_XML_BINARY,
    EPOCH_PARQUET
]
EPOCH_SPECTRA_SOLUTION = EPOCH_SOLUTION / 'epoch_spectra_archive_solution.npz'

# Anonymised
STELLAR_SOURCE_ID = 9876543253
SECOND_STELLAR_SOURCE_ID = 9876543252
