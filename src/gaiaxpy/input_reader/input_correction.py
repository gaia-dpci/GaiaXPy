"""Apply the DR4 input coefficient correction and its approximate inverse.
This correction does not apply to DR3 data.

The correction adjusts BP and RP coefficients before computing spectra or
synthetic photometry, using the table distributed with GaiaXPy.

The correction is described in "De Angeli, F., et al. (2026).
Gaia Data Release 4: The BP/RP low-resolution spectral data".

This module also provides an approximate inverse used by the simulator.
"""

import numpy as np

from gaiaxpy.core.satellite import BANDS
from gaiaxpy.input_reader.utils import get_correction_file_path, read_correction_file


def prepare_corrections(correction_df=None):
    """Prepare correction arrays and bin limits for each photometer.

    Args:
        correction_df (pandas.DataFrame or None): Table containing xp, mag_min,
            mag_max and corr columns. If omitted, read the bundled table.

    Returns:
        dict: One entry per photometer, containing sorted bin limits, stacked
        correction arrays and the outer lower and upper bounds.

    Raises:
        ValueError: The table has no entries for BP or RP.

    Notes:
        This prepares the table once per call; it does not cache it between calls.
    """
    if correction_df is None:
        correction_df = read_correction_file()
    missing_bands = set(BANDS) - set(correction_df['xp'])
    if missing_bands:
        raise ValueError(f'No corrections available for: {sorted(missing_bands)}')

    corrections_by_band = {}
    for xp, group in correction_df.groupby('xp', sort=False):
        group = group.sort_values('mag_min')
        mag_min = group['mag_min'].to_numpy()
        mag_max = group['mag_max'].to_numpy()
        corrections_by_band[xp] = {
            'mag_min': mag_min,
            'mag_max': mag_max,
            'corr': np.stack(group['corr'].to_numpy()),
            'lower_bound': mag_min[0],
            'upper_bound': mag_max[-1]
        }
    return corrections_by_band


def _is_missing(coeff, xp):
    """Accept a non-empty one-dimensional coefficient array or a missing NaN.

    Returns True for NaN and False for a valid array. Invalid shapes and empty
    arrays raise ValueError; other cell types raise TypeError.
    """
    if isinstance(coeff, np.ndarray):
        if coeff.size == 0:
            raise ValueError(f'Empty {xp} coefficient array')
        if coeff.ndim != 1:
            raise ValueError('Expected a one-dimensional coefficient array')
        return False

    if isinstance(coeff, (float, np.floating)) and np.isnan(coeff):
        return True

    raise TypeError('Expected a NumPy coefficient array or NaN.')


def _get_correction_index(coeff, corrections, xp):
    """Select the unique correction bin using the first coefficient.

    Values outside the table range are clipped to its outer limits. Bin bounds
    are inclusive. A non-numeric first coefficient raises TypeError; non-finite
    values or a non-unique match raise ValueError.
    """
    bin_parameter = coeff[0]
    if not isinstance(bin_parameter, (int, float, np.integer, np.floating)):
        raise TypeError(f"Variable 'bin_parameter' should be a number, but is {type(bin_parameter).__name__}.")
    if np.isnan(bin_parameter):
        raise ValueError('The first coefficient cannot be nan. The coefficients cannot be corrected')
    if not np.isfinite(bin_parameter):
        raise ValueError(f'Invalid bin parameter for {xp}: {bin_parameter}. The first coefficient must '
                         'be finite to select a correction.')

    bin_parameter = np.clip(bin_parameter, corrections['lower_bound'], corrections['upper_bound'])
    matches = ((corrections['mag_min'] <= bin_parameter) & (bin_parameter <= corrections['mag_max']))
    indices = np.flatnonzero(matches)

    if indices.size != 1:
        raise ValueError(f'Expected exactly one correction for {xp} at mag={bin_parameter}, found {indices.size}')

    return indices[0]


def _get_correction_array(coeff, corrections, index, xp):
    """Return a selected correction array after checking its coefficient shape.

    Raises ValueError when the correction and coefficient array shapes differ.
    """
    correction_array = corrections['corr'][index]
    if correction_array.shape != coeff.shape:
        raise ValueError(f'Correction for {xp} has shape {correction_array.shape}, but coefficients have shape '
                         f'{coeff.shape}')
    return correction_array


def correct_coefficients(coeff, corrections, xp):
    """Add the correction selected using the original first coefficient.

    Args:
        coeff (numpy.ndarray or float): One-dimensional coefficient array, or
            NaN for a missing photometer.
        corrections (dict): Prepared correction entry for this photometer.
        xp (str): Photometer label used in validation messages.

    Returns:
        numpy.ndarray or float: A new corrected array, or the missing NaN.

    Notes:
        The supplied coefficients are not modified. Invalid arrays, bin values
        or correction shapes raise errors from the lookup helpers.
    """
    if _is_missing(coeff, xp):
        return coeff
    index = _get_correction_index(coeff, corrections, xp)
    return coeff + _get_correction_array(coeff, corrections, index, xp)


def anti_correct_coefficients(coeff, corrections, xp):
    """Subtract a correction, retrying once if the first coefficient changes bins.

    Args:
        coeff (numpy.ndarray or float): One-dimensional coefficient array, or NaN.
        corrections (dict): Prepared correction entry for this photometer.
        xp (str): Photometer label used in validation messages.

    Returns:
        numpy.ndarray or float: A new array with the correction subtracted, or
        the missing NaN.

    Notes:
        Both subtractions start from the original coefficients. The result after
        the retry is returned even if it changes bins again. This is an
        approximate inverse; the input array is not modified.
    """
    if _is_missing(coeff, xp):
        return coeff
    index = _get_correction_index(coeff, corrections, xp)
    result = coeff - _get_correction_array(coeff, corrections, index, xp)
    retry_index = _get_correction_index(result, corrections, xp)
    if retry_index != index:
        result = coeff - _get_correction_array(coeff, corrections, retry_index, xp)
    return result


def anti_correct_data(data, *, applied_files=None):
    """Subtract corrections from the coefficient columns present in a table.

    Args:
        data (pandas.DataFrame): Coefficient table. BP, RP or both may be present.
        applied_files (list or None): Optional list to which the correction-file
            path is appended when at least one coefficient array is processed.

    Returns:
        pandas.DataFrame: A copy with the available coefficient arrays corrected.
        Source order, other columns and DataFrame metadata are retained. Input
        arrays are not modified. Empty input returns a copy without reading
        the correction table.
    """
    output = data.copy()
    if data.empty:
        return output
    corrections_by_band = prepare_corrections()
    for xp in BANDS:
        column = f'{xp}_coefficients'
        if column in data:
            output[column] = [anti_correct_coefficients(coeff, corrections_by_band[xp], xp)
                              for coeff in data[column]]
    if applied_files is not None and any(
            isinstance(coeff, np.ndarray) for xp in BANDS if f'{xp}_coefficients' in data
            for coeff in data[f'{xp}_coefficients']):
        applied_files.append(get_correction_file_path())
    return output
