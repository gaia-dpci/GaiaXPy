"""Describe the files and output correction used by a simulator run."""
from gaiaxpy.core.output_metadata import collect_config_metadata, collect_output_metadata


def build_simulator_metadata(release, config_files, models, bands, correction_files,
                             apply_coefficient_correction: bool = True):
    """Collect configuration provenance and output-correction details.

    Args:
        release (str): Gaia release used for the simulation.
        config_files (dict): Dispatcher paths, including basis_config and ext_bases.
        models (iterable of str or pathlib.Path): Instrument ensembles actually used.
        bands (iterable of str): Processed band labels, in output order.
        correction_files (iterable of str or pathlib.Path): Coefficient-correction
            files recorded during output subtraction.
        apply_coefficient_correction (bool): Whether output subtraction was requested.

    Returns:
        dict: Shared output metadata, processed bands and an output_correction
        record containing the subtraction status, files and maximum bin retries.
        The GaiaXPy package version is recorded separately from file metadata.
    """
    files = [config_files['basis_config'], config_files['ext_bases'], *models]
    metadata = collect_output_metadata('simulate', release, files)
    metadata['bands'] = list(bands)
    correction = {'operation': 'subtract', 'status': 'applied' if correction_files else 'not_applied',
                  'max_bin_retries': 1, 'files': collect_config_metadata(correction_files)}
    if not apply_coefficient_correction:
        correction['reason'] = 'Disabled by the user.'
    elif not correction_files:
        correction['reason'] = 'No coefficient arrays were available to correct.'
    metadata['output_correction'] = correction
    return metadata
