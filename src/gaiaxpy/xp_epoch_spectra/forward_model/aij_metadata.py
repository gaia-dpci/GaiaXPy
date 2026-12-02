"""Record the calibration files and band selections used by evaluate_aij."""
from gaiaxpy.core.custom_errors import InvalidReleaseError
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import collect_output_metadata
from gaiaxpy.xp_epoch_spectra.calibration.lazy_calibration_library import LazyCalibrationLibrary
from gaiaxpy.xp_epoch_spectra.satellite import XpType


def build_aij_metadata(used_libraries, recover_non_nominal, release):
    """Build output provenance from the calibration libraries actually used.

    Args:
        used_libraries (mapping): XpType keys and calibration sources used during
            evaluation.
        recover_non_nominal (bool): Requested recovery setting, stored as a boolean.
        release (str): Release label. Only 'dr4' is accepted.

    Returns:
        dict: Shared output metadata with evaluated_bands and the recovery flag.
        File provenance is included for LazyCalibrationLibrary instances, using
        their load-time metadata snapshots. A shared resolved file path is listed
        once, with its bands grouped in file_used_for_bands. Other calibration
        sources contribute band labels without an inferred file identity.

    Raises:
        InvalidReleaseError: release is not 'dr4'.
    """
    if release != RELEASES.dr4:
        raise InvalidReleaseError(release)
    metadata = collect_output_metadata('evaluate_aij', release, [])
    metadata['evaluated_bands'] = []
    metadata['recover_non_nominal'] = bool(recover_non_nominal)
    file_indices = {}

    for xp in (XpType.BP, XpType.RP):
        if xp not in used_libraries:
            continue

        band = xp.name.lower()
        metadata['evaluated_bands'].append(band)
        library = used_libraries[xp]

        # Eager/hand-built calibration sources have no verified file provenance.
        if not isinstance(library, LazyCalibrationLibrary):
            continue

        if library.source_path not in file_indices:
            file_indices[library.source_path] = len(metadata['configuration_files'])
            entry = library.configuration_file
            entry['file_used_for_bands'] = []
            metadata['configuration_files'].append(entry)

        file_index = file_indices[library.source_path]
        metadata['configuration_files'][file_index]['file_used_for_bands'].append(band)

    return metadata
