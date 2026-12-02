"""Read per-source Avro records and convert their individual transit entries."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import fastavro
import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.spectra.epoch_spectra import EpochSpectra

# String names as they appear in the SourceCcdSpectraAmdb/CcdSpectrumAmdb avro schema, distinct
# from the byte-coded enums used by the calibration/epoch-spectrum gbin formats, so these are
# mapped by name rather than by the IntEnum constructors used elsewhere.
_XP_TYPE_BY_NAME = {'BP': XpType.BP, 'RP': XpType.RP}
_WINDOW_CLASS_BY_NAME = {'OneD': XpWindowClass.ONE_D, 'TwoD': XpWindowClass.TWO_D}
_GATE_BY_NAME = {
    'None': CcdGate.NONE,
    'Gate05': CcdGate.GATE05,
    'Gate07': CcdGate.GATE07,
    'Gate09': CcdGate.GATE09,
    'Gate11': CcdGate.GATE11,
}


def load_epoch_spectra_from_avro(path: str | Path, source_ids: Iterable[int] | None = None) \
        -> dict[int, list[EpochSpectrum]]:
    """
    Load epoch spectra from a SourceCcdSpectra avro file. Unlike the gbin format, this one is
    organised per source (one top-level record per (source, photometer), each holding an array of
    per-transit spectra), and its PWL positions are already decoded (unlike gbin's fixed-point
    encoding). A top-level `masks` list (present in some, not all, exports of this format) carries
    outlier sample indices keyed by transit id, separately from the per-transit `spec` entries.

    Args:
        path: path to the avro file
        source_ids: if given, only epoch spectra for these source ids are read

    Returns:
        epoch spectra (BP and RP together) grouped by source id
    """
    wanted = set(source_ids) if source_ids is not None else None
    output = EpochSpectra()

    with open(path, 'rb') as file:
        for raw_record in fastavro.reader(file):
            record: dict[str, Any] = cast(dict[str, Any], raw_record)
            source_id = int(record['sourceId'])
            if wanted is not None and source_id not in wanted:
                continue

            xp = _XP_TYPE_BY_NAME[record['type']]
            masked_samples_by_transit = _masked_samples_by_transit(record.get('masks'))
            epochs = [
                _convert_spec(spec, xp, masked_samples_by_transit)
                for spec in (record.get('spec') or [])
                if spec is not None
            ]
            output.setdefault(source_id, []).extend(epochs)

    return output


def _masked_samples_by_transit(masks: list[Any] | None) -> dict[int, np.ndarray]:
    """Index the optional mask records by integer transit ID.

    Args:
        masks (list or None): Records with transitId and maskedSamples fields.
            None entries in the list are skipped.

    Returns:
        dict[int, numpy.ndarray]: Integer masked-sample arrays. Missing or empty
        input gives an empty dictionary. The last record wins for repeated IDs.
    """
    if not masks:
        return {}
    return {int(mask['transitId']): np.asarray(mask['maskedSamples'], dtype=int) for mask in masks if mask is not None}


def _convert_spec(spec: Any, xp: XpType, masked_samples_by_transit: dict[int, np.ndarray]) -> EpochSpectrum:
    """Copy one Avro transit entry into an EpochSpectrum.

    Args:
        spec (mapping): Per-transit record from the source's spec sequence.
        xp (XpType): Photometer decoded from the parent source record.
        masked_samples_by_transit (dict[int, numpy.ndarray]): Optional mask arrays
            indexed by transit ID.

    Returns:
        EpochSpectrum: Object with floating-point sample arrays and the matching
        masked-sample array, or None in that field when no mask record exists.

    Raises:
        KeyError: Required fields or recognised enum names are missing.
    """
    transit_id = int(spec['transitId'])
    return EpochSpectrum(
        transit_id=transit_id,
        xp=xp,
        window_class=_WINDOW_CLASS_BY_NAME[spec['wc']],
        gate=_GATE_BY_NAME[spec['acq']['gate']['gate']],
        ac_win_centre=float(spec['acq']['window']['acWinCen']),
        ac_ce=float(spec['acCentringError']),
        ac_rate=float(spec['acRate']),
        obs_ars=float(spec['obsArs']['value']),
        pwl=np.asarray(spec['refPos']['values'], dtype=float),
        flux=np.asarray(spec['values'], dtype=float),
        flux_error=np.asarray(spec['errors'], dtype=float),
        masked_samples=masked_samples_by_transit.get(transit_id)
    )
