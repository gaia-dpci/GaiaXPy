from sys import stdout

import numpy as np
import pandas as pd
from tqdm import tqdm

from gaiaxpy.config.paths import bspline_bases_file
from gaiaxpy.converter.config import _get_transposed_design_matrix
from gaiaxpy.core.custom_errors import InvalidReleaseError
from gaiaxpy.core.generic_functions import parse_config
from gaiaxpy.core.generic_variables import pbar_colour, pbar_message, pbar_units, RELEASES
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader.required_columns import DESIGN_INPUT_COLUMNS
from gaiaxpy.xp_epoch_spectra.forward_model.design_metadata import build_design_metadata

_REQUIRED_COLUMNS = DESIGN_INPUT_COLUMNS
__FUNCTION_KEY = 'design'


def _evaluate_band_design(pwl_values, band: str, bases_config) -> np.ndarray:
    """
    Evaluate one design matrix per non-missing pseudo-wavelength array.
    """
    output = np.empty(len(pwl_values), dtype=object)
    output[:] = None

    valid_positions = []
    valid_pwls = []
    lengths = []

    for position, pwl in enumerate(pwl_values):
        if pwl is None or (np.isscalar(pwl) and pd.isna(pwl)):
            continue

        pwl = np.asarray(pwl, dtype=float)
        valid_positions.append(position)
        valid_pwls.append(pwl)
        lengths.append(len(pwl))

    if not valid_pwls:
        return output

    sampling = np.concatenate(valid_pwls)

    # evaluate_design returns (n_samples, n_coefficients) orientation needed for a_ij @ design
    design = _get_transposed_design_matrix(sampling, bases_config, band).get_design_matrix().T

    split_at = np.cumsum(lengths)[:-1]
    matrices = np.split(design, split_at)
    for position, matrix in zip(valid_positions, matrices):
        output[position] = matrix

    return output


def evaluate_design(data: pd.DataFrame, *, disable_info: bool = False) -> pd.DataFrame:
    """
    Evaluate XP design matrices at the pseudo-wavelength neighbourhoods produced by ``evaluate_aij``.

    The input DataFrame must contain ``bp_pwl_neighbour`` and ``rp_pwl_neighbour``. Two columns are added to a copy of
    the input DataFrame: ``bp_design`` and ``rp_design``. Each non-missing entry is a matrix with shape
    ``(n_pseudo_wavelengths, n_coefficients)``. Missing photometers are represented by ``None``.

    Args:
        data (DataFrame): Output from :func:`evaluate_aij` or a compatible DataFrame containing the BP/RP neighbour
            pseudo-wavelength columns.
        disable_info (bool): Suppress the progress bar. Warnings and errors remain visible.

    Returns:
        DataFrame: A copy of the input with ``bp_design`` and ``rp_design`` columns added.

    Raises:
        TypeError: ``data`` is not a pandas DataFrame.
        ValueError: A required pseudo-wavelength-neighbour column is missing.
    """
    release = RELEASES.dr4
    if release != RELEASES.dr4:
        raise InvalidReleaseError(release)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"'data' must be of type 'pandas.DataFrame', but is {type(data).__name__}.")

    missing_columns = [column for column in _REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f'Missing required columns: {missing_columns}.')

    bases_config = parse_config(bspline_bases_file)
    output = data.copy()
    with tqdm(total=len(BANDS), desc=pbar_message[__FUNCTION_KEY], unit=pbar_units[__FUNCTION_KEY],
              leave=False, colour=pbar_colour, file=stdout, disable=disable_info) as progress:
        for band in BANDS:
            progress.set_postfix_str(band.upper())
            output[f'{band}_design'] = _evaluate_band_design(output[f'{band}_pwl_neighbour'].to_numpy(), band,
                                                             bases_config)
            progress.update(1)
    evaluated_bands = [band for band in BANDS if any(matrix is not None for matrix in output[f'{band}_design'])]
    output.attrs[OUTPUT_METADATA_KEY] = build_design_metadata(data, bspline_bases_file, evaluated_bands, release)
    return output
