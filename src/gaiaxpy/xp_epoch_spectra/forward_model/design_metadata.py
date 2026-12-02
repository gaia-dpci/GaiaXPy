"""Append design-evaluation provenance without modifying the input table metadata."""
from copy import deepcopy

from gaiaxpy.core.custom_errors import InvalidReleaseError
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY, collect_config_metadata, collect_output_metadata
from gaiaxpy.core.version import __version__


def build_design_metadata(data, bases_file, evaluated_bands, release):
    """Record a design-evaluation operation and its basis-file provenance.

    Args:
        data (pandas.DataFrame): Input whose gaiaxpy_metadata attr, if present,
            is deep-copied before adding the operation.
        bases_file (str or pathlib.Path): Basis configuration file used.
        evaluated_bands (sequence of str): Band labels actually evaluated.
        release (str): Release label. Only 'dr4' is accepted.

    Returns:
        dict: Existing provenance plus a new operations entry, or fresh metadata
        if the input has none. The operation records the package version, release
        and bands. Basis-file metadata is included only if a band was evaluated.

    Raises:
        InvalidReleaseError: release is not 'dr4'.
        ValueError: Existing gaiaxpy_metadata is not a dictionary, or its operations
            entry is not a list.
    """
    if release != RELEASES.dr4:
        raise InvalidReleaseError(release)
    if OUTPUT_METADATA_KEY in data.attrs:
        original = data.attrs[OUTPUT_METADATA_KEY]
        if not isinstance(original, dict):
            raise ValueError('Output gaiaxpy_metadata must be a dictionary.')
        metadata = deepcopy(original)
    else:
        metadata = collect_output_metadata('evaluate_design', release, [])

    operations = metadata.setdefault('operations', [])
    if not isinstance(operations, list):
        raise ValueError('Output metadata operations must be a list.')

    files = collect_config_metadata([bases_file]) if evaluated_bands else []
    for entry in files:
        entry['file_used_for_bands'] = list(evaluated_bands)
    operations.append({'function': 'evaluate_design', 'gaiaxpy_version': __version__,
                       'data_release': release, 'configuration_files': files,
                       'evaluated_bands': list(evaluated_bands)})
    return metadata
