"""Read Archive-format transit rows and group the resulting epoch objects."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from gaiaxpy.core.generic_variables import RELEASES
from gaiaxpy.core.release_resolution import parse_release
from gaiaxpy.core.satellite import BANDS
from gaiaxpy.core.server import get_epoch_spec_retrieval_type_for_archive
from gaiaxpy.input_reader.input_reader import InputReader
from gaiaxpy.input_reader.source_ids import validate_source_ids
from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.spectra.epoch_spectra import EpochSpectra

# The archive doesn't expose an AL centring error (or the observed ARS position it derives from)
# in this export, unlike gbin/avro, there is no bp_obs_ars/rp_obs_ars column at all. Until the
# archive adds one, epoch spectra loaded from this format use the nominal ARS reference, i.e.
# al_ce=0.0, rather than the transit's true (unknown) value.
_NOMINAL_OBS_ARS = 30.0


def load_epoch_spectra(input_data: str | Path | int | Iterable[int] | pd.DataFrame | pd.Series,
                       source_ids: int | Iterable[int] | None = None, username: str | None = None,
                       password: str | None = None, credentials_file: str | Path | None = None,
                       release: str = RELEASES.dr4, *, remove_missing: bool = False,
                       disable_info: bool = False) -> dict[int, list[EpochSpectrum]]:
    """
    Load XP epoch spectra from the Gaia Archive or from a downloaded ``EPOCH_SPECTRUM_XP`` file.

    A source ID or iterable of source IDs, including a list or tuple, is retrieved
    from the Gaia DR4 Archive.
    Supported local input formats are CSV, ECSV, FITS, VOTable XML (plain and binary), and Parquet.
    Each input row represents a transit and contains the BP and RP spectrum fields side by side.
    If a spectrum is absent for one of the photometers, no :class:`EpochSpectrum` is created for
    that photometer.

    The dictionary-compatible result retains original transit identities in ``transit_keys``,
    including rows without either photometer, so ``evaluate_aij`` can preserve those rows.
    Set ``remove_missing=True`` to omit transits without either BP or RP spectra. Transits
    with one available photometer are retained. Sources with no retained transits are omitted.

    The Archive representation contains pseudo-wavelength, flux, flux error, and masked-sample
    arrays directly. Unlike the GBIN and AVRO representations, it does not contain the observed
    ARS position needed to derive the AL centring error. Epoch spectra loaded from Archive files
    therefore use the nominal ARS reference, corresponding to ``al_ce=0.0``.

    Args:
        input_data: Path to an Archive file, DataFrame, single transit row as a
            Series, ADQL query, source ID, or iterable of source IDs such as a list or tuple.
        source_ids: Source ID or iterable of source IDs, including a list or tuple,
            to retain from the loaded data. If omitted, retain all loaded sources.
        username: Optional Cosmos username. If supplied without a password, GaiaXPy prompts for it.
        password: Cosmos password to use with ``username``.
        credentials_file: Astroquery credentials file. Cannot be combined with username/password.
        release: Gaia data release. XP epoch spectra are only available for DR4. Default is DR4.
        remove_missing: If True, omit transits with neither BP nor RP available. Default is False.
        disable_info: Suppress routine messages, including Archive information. Warnings, errors and required
            login prompts remain visible.

    Returns:
        BP and RP epoch spectra grouped by source ID.

    Raises:
        TypeError: ``remove_missing`` is not boolean, or the input contains an invalid source-ID
            selection.
        ValueError: The requested or detected release is not DR4, or source-ID validation fails.
    """
    if not isinstance(remove_missing, (bool, np.bool_)):
        raise TypeError('remove_missing must be a boolean.')

    data = _read_epoch_spectra_rows(
        input_data, username=username, password=password, credentials_file=credentials_file, release=release,
        disable_info=disable_info
    )

    if source_ids is None:
        wanted = None
    elif isinstance(source_ids, (int, np.integer)):
        wanted = {int(source_ids)}
    else:
        wanted = set(source_ids)
    output = EpochSpectra()

    for _, row in data.iterrows():
        source_id = int(row["source_id"])

        if wanted is not None and source_id not in wanted:
            continue

        epochs = _convert_row(row)
        if remove_missing and not epochs:
            continue
        output.setdefault(source_id, []).extend(epochs)
        output._record_transit(source_id, int(row['transit_id']))

    return output


def _read_epoch_spectra_rows(input_data: str | Path | int | Iterable[int] | pd.DataFrame | pd.Series,
                             username: str | None = None,
                             password: str | None = None, credentials_file: str | Path | None = None,
                             release: str = RELEASES.dr4, *, disable_info: bool = False) -> pd.DataFrame:
    """Read transit rows through InputReader, without creating epoch objects.

    Args:
        input_data (str, pathlib.Path, int, iterable of int, pandas.DataFrame or pandas.Series):
            Archive-format file, DataFrame, single transit row as a Series, ADQL query,
            single integer source ID,
            or source-ID selection including a list or tuple. Selections may mix
            integers and decimal integer strings, normalised before retrieval. Loaded object mappings are rejected.
        username (str or None): Username passed to InputReader for Archive access.
        password (str or None): Password passed to InputReader.
        credentials_file (str, pathlib.Path or None): Credentials file passed to
            InputReader; cannot be combined with username or password.
        release (str): Requested release. Defaults to 'dr4'.
        disable_info (bool): Suppress routine reading and Archive messages.

    Returns:
        pandas.DataFrame: Prepared transit rows, in reader order. InputReader
        normalises recognised array fields before this function returns them.

    Raises:
        TypeError: input_data is a mapping, a boolean source ID, or an invalid
            source-ID iterable.
        ValueError: The requested or detected release is not DR4, or source-ID
            validation fails. Reading and authentication errors reach the caller.
    """
    release = parse_release(release)
    if release != RELEASES.dr4:
        raise ValueError('XP epoch spectra are only available for DR4 data')

    if isinstance(input_data, Mapping):
        raise TypeError('Expected an epoch-spectrum file, DataFrame, query or source IDs. '
                        'Pass loaded epoch spectra directly to evaluate_aij.')
    if isinstance(input_data, (bool, np.bool_)):
        raise TypeError('An Archive source ID must be an integer, not a boolean.')
    if isinstance(input_data, (int, np.integer)) and not isinstance(input_data, (bool, np.bool_)):
        archive_sources = validate_source_ids([input_data])
    elif isinstance(input_data, Iterable) and not isinstance(input_data, (str, Path, pd.DataFrame, pd.Series)):
        archive_sources = validate_source_ids(input_data)
    else:
        archive_sources = None

    reader_input = archive_sources if archive_sources is not None else input_data
    reader = InputReader(
        reader_input, load_epoch_spectra, truncation=False, input_correction=False,
        disable_info=disable_info, user=username, password=password, release=release,
        credentials_file=credentials_file, retrieval_type=get_epoch_spec_retrieval_type_for_archive()
    )
    data, _, detected_release = reader.read()
    if detected_release != RELEASES.dr4:
        raise ValueError('XP epoch spectra are only available for DR4 data')
    return data


def _is_missing_array(value) -> bool:
    """Recognise missing Archive array fields before object conversion.

    Args:
        value (object): Field value already normalised by InputReader.

    Returns:
        bool: True for None, pandas.NA, a floating-point NaN, or an empty list, tuple or
        NumPy array. An array containing NaN entries is not itself missing.
    """
    return (
            value is None
            or value is pd.NA
            or (isinstance(value, (float, np.floating)) and np.isnan(value))
            or (isinstance(value, (list, tuple, np.ndarray)) and len(value) == 0)
    )


def _parse_archive_array(value, dtype=None) -> np.ndarray:
    """Convert a normalised array field to a NumPy array.

    Args:
        value (array-like): Value prepared by InputReader. Text parsing happens
            upstream, rather than in this helper.
        dtype (object or None): NumPy dtype override, or None to infer it.

    Returns:
        numpy.ndarray: Converted values. An existing compatible array may be
        returned without copying.
    """
    return np.asarray(value, dtype=dtype)


def _convert_row(row: dict[str, str]) -> list[EpochSpectrum]:
    """Create epoch objects for the photometers present in one transit row.

    Args:
        row (mapping or pandas.Series): Normalised Archive-format row containing
            source/transit fields and the BP/RP array and acquisition fields.

    Returns:
        list[EpochSpectrum]: BP then RP when available, or an empty list when
        both pseudo-wavelength arrays are missing. Missing masked-sample arrays
        are passed to the object as None.

    Raises:
        ValueError: A present photometer has missing flux, or an enum value is
            invalid. Missing required row fields raise KeyError.
    """
    epochs = []
    for xp, prefix in ((XpType.BP, BANDS.bp), (XpType.RP, BANDS.rp)):
        pwl = row[f'{prefix}_pseudo_wavelength']
        if _is_missing_array(pwl):
            continue

        flux = row[f'{prefix}_flux']
        if _is_missing_array(flux):
            raise ValueError('Flux cannot be NaN' if flux is not None else 'Flux cannot be None')

        flux_error = row[f'{prefix}_flux_error']
        masked_samples = row[f'{prefix}_masked_samples']
        masked_samples = (
            None if _is_missing_array(masked_samples)
            else _parse_archive_array(masked_samples, dtype=int)
        )

        epochs.append(
            EpochSpectrum(
                transit_id=int(row['transit_id']),
                xp=xp,
                window_class=XpWindowClass(int(row['window_class'])),
                gate=CcdGate(int(row[f'{prefix}_gate'])),
                ac_win_centre=float(row[f'{prefix}_ac_window_centre']),
                ac_ce=float(row[f'{prefix}_ac_ce']),
                ac_rate=float(row[f'{prefix}_ac_rate']),
                obs_ars=_NOMINAL_OBS_ARS,
                pwl=_parse_archive_array(pwl),
                flux=_parse_archive_array(flux),
                flux_error=_parse_archive_array(flux_error),
                masked_samples=masked_samples
            )
        )
    return epochs
