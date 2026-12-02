from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from gaiaxpy.core.generic_functions import _warning
from gaiaxpy.core.generic_variables import pbar_colour, RELEASES
from gaiaxpy.core.output_metadata import OUTPUT_METADATA_KEY
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra import Calibration
from gaiaxpy.xp_epoch_spectra.calibration.calibration_library import CalibrationSource
from gaiaxpy.xp_epoch_spectra.forward_model.aij_metadata import build_aij_metadata
from gaiaxpy.xp_epoch_spectra.satellite import XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.spectra.archive_file_loader import _convert_row, _read_epoch_spectra_rows
from gaiaxpy.xp_epoch_spectra.spectra.epoch_spectra import EpochSpectra


def _evaluate_epoch_aij(epoch: EpochSpectrum, library: CalibrationSource,
                        calibration: Calibration | None = None,
                        recover_non_nominal: bool = False) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Evaluate a_ij and its column pseudo-wavelengths for one epoch spectrum."""
    if calibration is None:
        calibration = library.get_calibration_for_epoch_spectrum(epoch)
        if non_nominal_case(calibration, epoch):
            if recover_non_nominal:
                calibration = library.get_calibration(obmt=epoch.obmt, fov=epoch.fov, row=epoch.row,
                                                      window_class=XpWindowClass.TWO_D, gate=epoch.gate)
            else:
                _warning(
                    f'No instrument calibration is available for non-nominal transit '
                    f'{epoch.transit_id} ({epoch.xp.name}): 1D window with {epoch.gate.name}. '
                    f'Set recover_non_nominal=True to use the corresponding 2D calibration.'
                )
                return None, None

        if calibration is None:
            _warning(
                f'No matching instrument calibration for transit {epoch.transit_id} ({epoch.xp.name}): '
                f'FoV={epoch.fov.name}, CCD row={epoch.row.name}, '
                f'window class={epoch.window_class.name}, gate={epoch.gate.name}. '
                f'The corresponding a_ij matrix will be None.'
            )
            return None, None

    model = library.model
    aij = model.evaluate(calibration, epoch.pwl, ac_pos=epoch.ac_win_centre, al_ce=epoch.al_ce, ac_ce=epoch.ac_ce,
                         ac_rate=epoch.ac_rate)
    return aij, model.get_all_neighbour_samples_pwls(epoch.pwl)


def non_nominal_case(calibration: Calibration | None, epoch: EpochSpectrum) -> bool | Any:
    return calibration is None and epoch.window_class == XpWindowClass.ONE_D and int(epoch.gate) < 4


def _loaded_epoch_rows(spectra: Mapping[int, list[EpochSpectrum]]) -> pd.DataFrame:
    """Validate a loaded source mapping and group its objects into transit rows.

    Args:
        spectra (mapping): Integer source IDs mapped to lists or tuples of
            EpochSpectrum objects. Boolean keys are rejected.

    Returns:
        pandas.DataFrame: source_id, transit_id, bp_epoch_spectrum and
        rp_epoch_spectrum columns. Missing photometers use None. Objects are
        retained directly. Source/transit order follows the mapping unless an
        EpochSpectra transit_keys record is available; recorded rows then come
        first, including retained transits with neither photometer available.

    Raises:
        TypeError: Source keys, sequences, epoch objects or photometer types
            are invalid.
        ValueError: More than one object has the same source, transit and photometer.
    """
    rows = []
    for source_id, epochs in spectra.items():
        if not isinstance(source_id, (int, np.integer)) or isinstance(source_id, (bool, np.bool_)):
            raise TypeError('Loaded epoch spectra must have integer source ID keys.')
        if not isinstance(epochs, (list, tuple)):
            raise TypeError(f'Expected a list or tuple of EpochSpectrum objects for source {source_id}.')
        transits = {}
        for epoch in epochs:
            if not isinstance(epoch, EpochSpectrum):
                raise TypeError(f'Expected EpochSpectrum objects for source {source_id}, '
                                f'got {type(epoch).__name__}.')
            if not isinstance(epoch.xp, XpType):
                raise TypeError(f'Expected an XpType photometer for source {source_id}.')
            row = transits.setdefault(epoch.transit_id, {
                'source_id': int(source_id), 'transit_id': epoch.transit_id,
                'bp_epoch_spectrum': None, 'rp_epoch_spectrum': None,
            })
            column = f'{epoch.xp.name.lower()}_epoch_spectrum'
            if row[column] is not None:
                raise ValueError(f'Duplicate {epoch.xp.name} spectrum for source {source_id}, '
                                 f'transit {epoch.transit_id}.')
            row[column] = epoch
        rows.extend(transits.values())
    if isinstance(spectra, EpochSpectra) and spectra.transit_keys:
        # Rows with neither photometer produce no EpochSpectrum, but must still appear in the result.
        by_key = {(row['source_id'], row['transit_id']): row for row in rows}
        original_keys = [key for key in spectra.transit_keys if key[0] in spectra]
        ordered_rows = [by_key.get(key, {'source_id': key[0], 'transit_id': key[1],
                                         'bp_epoch_spectrum': None, 'rp_epoch_spectrum': None})
                        for key in original_keys]
        original_key_set = set(original_keys)
        ordered_rows.extend(row for key, row in by_key.items() if key not in original_key_set)
        rows = ordered_rows
    return pd.DataFrame(rows, columns=['source_id', 'transit_id', 'bp_epoch_spectrum', 'rp_epoch_spectrum'])


def evaluate_aij(input_data: str | Path | int | Iterable[int] | pd.DataFrame | pd.Series
                             | Mapping[int, list[EpochSpectrum]],
                 calibration_libraries: Mapping[XpType, CalibrationSource],
                 username: str | None = None, password: str | None = None,
                 credentials_file: str | Path | None = None, *,
                 full: bool = False, recover_non_nominal: bool = False, disable_info: bool = False) -> pd.DataFrame:
    """
    Evaluate the instrument-response matrices for XP epoch spectra.

    The accepted inputs are the same Archive-format inputs as for :func:`load_epoch_spectra`: a local
    epoch-spectrum file, a DataFrame, a single transit row as a Series, a source ID,
    an iterable of source IDs
    (including a list or tuple), or an ADQL query. The returned DataFrame preserves
    one row per transit and contains the BP/RP ``a_ij`` matrices together with the pseudo-wavelength
    sampling corresponding to their columns. A missing photometer or unavailable instrument calibration is represented by ``None``.
    Missing calibrations produce a warning and do not interrupt processing.

    The grouped EpochSpectrum objects returned by the epoch-spectrum loaders are also accepted.
    These are evaluated locally, preserving their observed ARS and other calibration inputs.

    Args:
        input_data: Archive-format epoch spectra, a source ID, an iterable of source IDs
            (including a list or tuple), or an ADQL query. A mapping from integer source IDs
            to lists or tuples of loaded EpochSpectrum objects is also accepted.
        calibration_libraries: calibration source for each photometer.
        username: Cosmos username. If no password is supplied, Astroquery prompts for it.
        password: Cosmos password to use with ``username``.
        credentials_file: Astroquery credentials file. Cannot be combined with username/password.
        full: If true, return all columns in the input data.
        disable_info: Suppress routine messages and progress bars, including Archive information. Warnings,
            errors and required login prompts remain visible.
        recover_non_nominal: if True, a non-nominal 1D gated epoch with no exact calibration is
            retried using the corresponding 2D calibration. The gate and all other calibration selectors
            are preserved. By default, no substitute calibration is applied.

    Returns:
        one row per transit with source/transit identifiers and BP/RP forward-model data.

    Raises:
        TypeError: A loaded epoch-spectrum mapping contains invalid source IDs, sequences or
            objects, or an Archive-format input contains an invalid source-ID selection.
        ValueError: A loaded mapping contains duplicate spectra, a required calibration library or
            the input release is invalid.
    """
    if isinstance(input_data, Mapping):
        data = _loaded_epoch_rows(input_data)
        epoch_rows = ((row, [row[column] for column in ('bp_epoch_spectrum', 'rp_epoch_spectrum')
                             if row[column] is not None]) for _, row in data.iterrows())
    else:
        data = _read_epoch_spectra_rows(input_data, username=username, password=password,
                                        credentials_file=credentials_file, disable_info=disable_info)
        epoch_rows = ((row, _convert_row(row)) for _, row in data.iterrows())
    rows = []
    used_libraries = {}

    for row, epochs in tqdm(epoch_rows, total=len(data), colour=pbar_colour, disable=disable_info):
        result = {
            'source_id': int(row['source_id']),
            'transit_id': int(row['transit_id']),
            'bp_a_ij': None,
            'bp_pwl_neighbour': None,
            'rp_a_ij': None,
            'rp_pwl_neighbour': None
        }
        for epoch in epochs:
            library = calibration_libraries.get(epoch.xp)
            if library is None:
                raise ValueError(f'No calibration library provided for photometer {epoch.xp.name}.')
            aij, neighbour_pwls = _evaluate_epoch_aij(
                epoch, library, recover_non_nominal=recover_non_nominal
            )
            if aij is not None:
                used_libraries[epoch.xp] = library
            prefix = BANDS.bp if epoch.xp == XpType.BP else BANDS.rp
            result[f'{prefix}_a_ij'] = aij
            result[f'{prefix}_pwl_neighbour'] = neighbour_pwls

        rows.append(result)

    output_columns = ['source_id', 'transit_id', 'bp_a_ij', 'bp_pwl_neighbour', 'rp_a_ij', 'rp_pwl_neighbour']
    output_df = pd.DataFrame(rows, columns=output_columns)
    if full:
        columns_to_add = [column for column in data.columns if column not in output_df.columns]
        output_df[columns_to_add] = data[columns_to_add]

    output_df.attrs[OUTPUT_METADATA_KEY] = build_aij_metadata(used_libraries, recover_non_nominal, RELEASES.dr4)
    return output_df
