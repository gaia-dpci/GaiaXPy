"""Resolve GBIN inputs and convert their transit records into epoch objects."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.spectra.epoch_spectra import EpochSpectra

_PWL_SCALING_FACTOR = 500


def load_epoch_spectra_from_gbin(
        path: str | Path | Iterable[str | Path], source_ids: Iterable[int] | None = None
) -> dict[int, list[EpochSpectrum]]:
    """
    Load epoch spectra from PartCalSpecFovTransit(Sso) gbin file(s).

    Requires the GbinReader package, which is exclusively for internal use.

    Args:
        path: path to a single gbin file, a directory (all files ending in "gbin" within are
            read), or an explicit list of paths
        source_ids: if given, only epoch spectra for these source ids are read; other transits
            are skipped. If None, every transit in the input file(s) is read.

    Returns:
        epoch spectra (BP and RP together) grouped by source id. Gbin files are expected to be
        sorted by source id (records for a given source are contiguous); this is not enforced, but
        if it doesn't hold, epochs for the same source appearing in non-contiguous runs are still
        all collected under the same key.
    """
    try:
        from GbinReader import read_gbin
    except ImportError as exc:
        raise ImportError(
            'Reading epoch spectra gbin files requires the GbinReader package, which is not '
            'published anywhere pip can reach. Install it locally from its checkout, e.g. '
            '`pip install /path/to/PythonGbinReader`.'
        ) from exc

    wanted = set(source_ids) if source_ids is not None else None
    output = EpochSpectra()
    current_source_id: int | None = None
    current_epochs: list[EpochSpectrum] = []

    for file in _resolve_gbin_files(path):
        reader = read_gbin(str(file))
        try:
            for record in reader:
                source_id = int(record.sourceId)
                if wanted is not None and source_id not in wanted:
                    continue
                if source_id != current_source_id:
                    if current_source_id is not None and current_epochs:
                        output.setdefault(current_source_id, []).extend(current_epochs)
                    current_source_id = source_id
                    current_epochs = []
                current_epochs.extend(_convert_transit(record))
        finally:
            reader.close()

    if current_source_id is not None and current_epochs:
        output.setdefault(current_source_id, []).extend(current_epochs)
    return output


def _resolve_gbin_files(path: str | Path | Iterable[str | Path]) -> list[Path]:
    """Resolve a file, directory or explicit iterable of file paths.

    Args:
        path (str, pathlib.Path or iterable of paths): A directory selects its
            immediate '*.gbin' children in sorted order. An explicit iterable
            preserves its supplied order. A single file is returned as supplied.

    Returns:
        list[pathlib.Path]: Selected paths. Discovery is not recursive, and an
        empty directory gives an empty list. File existence is not checked here.
    """
    if isinstance(path, (str, Path)):
        candidate = Path(path)
        if candidate.is_dir():
            return sorted(candidate.glob('*.gbin'))
        return [candidate]
    return [Path(p) for p in path]


def _convert_transit(record: Any) -> list[EpochSpectrum]:
    """Convert available BP/RP entries from a decoded GBIN transit record.

    Args:
        record (object): Record exposing the fields expected by the GBIN loader.

    Returns:
        list[EpochSpectrum]: BP then RP when present. A None spectrum entry is
        skipped. Masked-sample values that are None or floating-point NaN are
        passed through as unavailable; present masks become integer arrays.
    """
    window_class = XpWindowClass(int(record.windowClass))
    per_xp = (
        (XpType.BP, record.bpSpec, record.bpGate, record.bpAcWindowCentre, record.bpAcCe, record.bpAcRate,
         record.bpMaskedSamples),
        (XpType.RP, record.rpSpec, record.rpGate, record.rpAcWindowCentre, record.rpAcCe, record.rpAcRate,
         record.rpMaskedSamples),
    )

    epochs = []
    for xp, spec, gate, ac_win_centre, ac_ce, ac_rate, masked_samples in per_xp:
        if spec is None:
            continue
        obs_ars = float(spec.observedArs)
        epochs.append(
            EpochSpectrum(
                transit_id=int(record.transitId),
                xp=xp,
                window_class=window_class,
                gate=CcdGate(int(gate)),
                ac_win_centre=float(ac_win_centre),
                ac_ce=float(ac_ce),
                ac_rate=float(ac_rate),
                obs_ars=obs_ars,
                pwl=_decode_pwls(np.asarray(list(spec.refAlPos), dtype=float), obs_ars),
                flux=np.asarray(list(spec.flux), dtype=float),
                flux_error=np.asarray(list(spec.fluxError), dtype=float),
                masked_samples=(None if masked_samples is None or (isinstance(masked_samples, (float, np.floating))
                                                                   and np.isnan(masked_samples))
                                else np.asarray(list(masked_samples), dtype=int))
            )
        )
    return epochs


def _decode_pwls(ref_al_pos: np.ndarray, ref: float) -> np.ndarray:
    """
    The raw gbin refAlPos values are a fixed-point encoding of the PWL positions,
    not the PWL positions themselves.
    """
    return (ref_al_pos - 0.5) / _PWL_SCALING_FACTOR + ref
