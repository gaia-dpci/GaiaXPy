"""Apply DR4 magnitude expressions and validity ranges from filter configurations.

The selected YAML filter supplies config.polynomialStandardisation.bands.
Expressions use Gaia Vega BP-RP colour, G magnitude and the target passband's
magnitude. Corrected magnitudes are converted back to flux. Configured ranges
add within_range flags and mask out-of-range photometry.
"""

import ast

import numpy as np
import pandas as pd

from gaiaxpy.core.custom_errors import InvalidReleaseError
from gaiaxpy.core.generic_functions import mag_to_flux, vars_to_arrays
from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.release_resolution import parse_release
from gaiaxpy.photometric_system.photometric_system import PhotometricSystem

_ALLOWED_NAMES = {'bp_rp', 'band_mag', 'g_mag', 'nan', 'power'}
_ALLOWED_NODE_TYPES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Name, ast.Load,
                       ast.Constant,
                       ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.BitAnd,
                       ast.BitOr,
                       ast.And, ast.Or, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.Mod)


def _validate_expression(expr):
    """Check and compile a configured magnitude, condition or range expression.

    Args:
        expr (str): Expression using bp_rp, band_mag, g_mag, nan, numeric
            operators, comparisons and the power function. Attribute access
            and other function names are not accepted.

    Returns:
        code: Compiled expression for evaluation without Python built-ins.

    Raises:
        SyntaxError: The expression is not valid Python expression syntax.
        ValueError: A node, name or function is outside the supported set.

    Notes:
        This checks expression structure, not compatible array shapes or valid
        arithmetic. Array conditions should use parenthesised comparisons joined
        with & or | rather than Python's scalar and/or operators.
    """
    tree = ast.parse(expr, mode='eval')
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODE_TYPES):
            raise ValueError(f"Unsupported expression element '{type(node).__name__}' in polynomial expression: {expr}")
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_NAMES:
            raise ValueError(f"Unsupported name '{node.id}' in polynomial expression: {expr}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id != 'power':
                raise ValueError(f"Only the 'power' function is supported in polynomial expressions: {expr}")
    return compile(tree, '<polynomial-standardisation>', 'eval')


def _eval_expression(expr, *, bp_rp, band_mag=None, g_mag):
    """Evaluate a validated expression using the supplied colour and magnitudes.

    Args:
        expr (str): Configured expression accepted by _validate_expression.
        bp_rp (float or array-like): Gaia Vega BP minus RP magnitude.
        band_mag (float, array-like or None): Current target-passband magnitude,
            or None when not needed by the expression.
        g_mag (float or array-like): Gaia Vega G magnitude.

    Returns:
        object: Expression result, normally a numeric or boolean array. Inputs
        are converted using vars_to_arrays; power is NumPy's power function.

    Notes:
        Expression validation, arithmetic and array-shape errors reach the caller.
    """
    bp_rp, g_mag = vars_to_arrays(bp_rp, g_mag)
    if band_mag is not None:
        bp_rp, band_mag, g_mag = vars_to_arrays(bp_rp, band_mag, g_mag)
    return eval(_validate_expression(expr), {'__builtins__': {}}, {'bp_rp': bp_rp, 'band_mag': band_mag, 'g_mag': g_mag,
                                                                   'nan': np.nan, 'power': np.power})


def _evaluate_band_correction(band_config, bp_rp, band_mag, g_mag):
    """Evaluate the configured output-magnitude rules for one passband.

    Args:
        band_config (dict): Non-empty correction list containing expression
            strings and optional condition strings. Expressions return the
            complete corrected magnitude, not just an additive offset.
        bp_rp (float or array-like): Reference Gaia Vega BP-RP colour.
        band_mag (float or array-like): Current target-passband magnitude.
        g_mag (float or array-like): Reference Gaia Vega G magnitude.

    Returns:
        object: Corrected magnitudes. The first matching conditional is applied,
        conditionals are all mutually exclusive; the last unconditional expression
        supplies the default. If conditional rules exist without a default,
        unmatched values become NaN.

    Raises:
        ValueError: The correction list is missing or empty.
    """
    corrections = band_config.get('correction')
    if not corrections:
        raise ValueError("Polynomial standardisation band config must contain a non-empty 'correction' list.")
    conditions = []
    choices = []
    default_expr = None
    for correction in corrections:
        expression = correction['expression']
        condition = correction.get('condition')
        if condition is None:
            default_expr = expression
        else:
            conditions.append(_eval_expression(condition, bp_rp=bp_rp, g_mag=g_mag))
            choices.append(_eval_expression(expression, bp_rp=bp_rp, band_mag=band_mag, g_mag=g_mag))
    if not conditions:
        return _eval_expression(default_expr, bp_rp=bp_rp, band_mag=band_mag, g_mag=g_mag)
    default = np.nan if default_expr is None else _eval_expression(default_expr, bp_rp=bp_rp, band_mag=band_mag,
                                                                   g_mag=g_mag)
    return np.select(conditions, choices, default=default)


def _evaluate_range_flag(band_config, bp_rp, g_mag):
    """Evaluate an optional passband validity condition.

    Args:
        band_config (dict): Optional range value, either an expression string
            or a mapping containing condition.
        bp_rp (float or array-like): Reference Gaia Vega BP-RP colour.
        g_mag (float or array-like): Reference Gaia Vega G magnitude.

    Returns:
        object or None: Evaluated range flags, or None when no non-empty
        range condition is configured.
    """
    range_config = band_config.get('range')
    if range_config is None:
        return None
    if isinstance(range_config, dict):
        range_config = range_config.get('condition')
    if not range_config:
        return None
    return _eval_expression(range_config, bp_rp=bp_rp, g_mag=g_mag)


def _get_poly_config(system):
    """Return the selected filter's polynomial-standardisation configuration, or None."""
    if hasattr(system.value, 'get_polynomial_standardisation'):
        return system.value.get_polynomial_standardisation()
    return None


def system_has_polynomial_standardisation(system):
    """Return whether the selected filter provides a polynomial-standardisation block.

    An empty block still counts as present; band completeness is checked on use.
    """
    return _get_poly_config(system) is not None


def any_system_has_polynomial_standardisation(photometric_systems):
    """Return whether any supplied system has a polynomial-standardisation block.

    Accept a single system or a list. This checks configuration presence, not
    whether the systems' releases support polynomial standardisation.
    """
    systems = photometric_systems if isinstance(photometric_systems, list) else [photometric_systems]
    return any(system_has_polynomial_standardisation(system) for system in systems)


def apply_poly_standardisation(input_photometry, release, photometric_system, gaia_reference_photometry=None,
                               metadata_records=None, *, disable_info=False):
    """Apply configured DR4 magnitude expressions and passband validity ranges.

    Args:
        input_photometry (pandas.DataFrame): Generated photometry with magnitude,
            flux and optional flux-error columns for the selected systems.
        release (str): Gaia release. Polynomial standardisation requires DR4.
        photometric_system (PhotometricSystem or list): Systems to inspect for
            polynomial-standardisation configurations.
        gaia_reference_photometry (pandas.DataFrame or None): Gaia Vega BP, RP
            and G magnitudes aligned with input rows. None uses the input table.
            The calling generator supplies the required reference configuration.
        metadata_records (list[dict] or None): Append polynomial-standardisation
            file records to this list when supplied.
        disable_info (bool): Suppress notices about bands with no configured validity range.

    Returns:
        pandas.DataFrame: For DR4, a copy with configured magnitudes replaced
        and fluxes recalculated using each band's zero point. A configured range
        adds a within_range column and sets out-of-range magnitudes, fluxes and
        existing flux errors to NaN. In-range flux errors are otherwise kept;
        they are not rescaled for the magnitude transformation. For another
        release without polynomial configurations, return the input unchanged.

    Raises:
        InvalidReleaseError: Polynomial standardisation is requested outside DR4.
        ValueError: A system band lacks a configuration, band and zero-point
            counts differ, or an expression contains unsupported elements.
        KeyError: A required photometry column or expression field is missing.

    Notes:
        Systems without a polynomial-standardisation block are left unchanged.
    """
    release = parse_release(release)
    if release.lower() != RELEASES.dr4:
        if any_system_has_polynomial_standardisation(photometric_system):
            raise InvalidReleaseError('Polynomial standardisation can only be applied to DR4 data.')
        return input_photometry

    output = input_photometry.copy()
    systems = photometric_system if isinstance(photometric_system, list) else [photometric_system]
    systems = [system for system in systems if system_has_polynomial_standardisation(system)]
    if not systems:
        return output

    if gaia_reference_photometry is None:
        gaia_reference_photometry = output
    gaia_label = PhotometricSystem.DR4_Gaia_Vega.get_system_full_label()
    bp_rp = (gaia_reference_photometry[f'{gaia_label}_mag_BP']
             - gaia_reference_photometry[f'{gaia_label}_mag_RP'])
    g_mag = gaia_reference_photometry[f'{gaia_label}_mag_G']

    range_columns = {}
    for system in systems:
        label = system.get_system_full_label()
        bands_config = _get_poly_config(system).get('bands', {})
        bands_without_range = []

        for band, zp in zip(system.get_bands(), system.get_zero_points(), strict=True):
            if band not in bands_config:
                raise ValueError(f"Band '{band}' not configured for polynomial standardisation in system '{label}'.")

            band_config = bands_config[band]
            mag_col = f'{label}_mag_{band}'
            flux_col = f'{label}_flux_{band}'
            flux_error_col = f'{label}_flux_error_{band}'
            within_range_col = f'{label}_within_range_{band}'

            ranges_values = _evaluate_range_flag(band_config, bp_rp, g_mag)
            updated_mag = _evaluate_band_correction(band_config, bp_rp, output[mag_col], g_mag)

            if ranges_values is not None:
                range_columns[within_range_col] = ranges_values
                # Mask the magnitude
                updated_mag = np.where(ranges_values, updated_mag, np.nan)
                # Mask the flux errors
                if flux_error_col in output:
                    output[flux_error_col] = np.where(ranges_values, output[flux_error_col], np.nan)
            else:
                bands_without_range.append(band)

            output[mag_col] = updated_mag
            output[flux_col] = mag_to_flux(updated_mag, zp)

        if bands_without_range and not disable_info:
            print(f"{label}: The filter's standardisation rules apply no validity-range check to "
                  f"{', '.join(bands_without_range)}, so this photometry has no within_range flag. "
                  "This is expected behaviour.")
        if metadata_records is not None and bands_config:
            metadata_records.append({'system': label, 'method': 'polynomial',
                                     'file': system.value.get_system_file()})
    if range_columns:
        output = pd.concat([output, pd.DataFrame(range_columns, index=output.index)], axis=1)
        # Concat does not preserve metadata
        output.attrs = input_photometry.attrs.copy()
    return output
