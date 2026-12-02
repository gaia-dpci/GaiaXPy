"""Provide in-memory calibration lookup and the shared calibration-source interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from gaiaxpy.spectrum.epoch_spectrum import EpochSpectrum
from gaiaxpy.xp_epoch_spectra.calibration.calibration import Calibration
from gaiaxpy.xp_epoch_spectra.calibration.instrument_model import InstrumentModel
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, CcdRow, Fov, XpType, XpWindowClass
from gaiaxpy.xp_epoch_spectra.satellite import fov as decode_fov
from gaiaxpy.xp_epoch_spectra.satellite import obmt as decode_obmt
from gaiaxpy.xp_epoch_spectra.satellite import row as decode_row


@runtime_checkable
class CalibrationSource(Protocol):
    """
    Structural interface for anything that can provide an InstrumentModel and select a Calibration
    for a given epoch spectrum. Both `CalibrationLibrary` (eager, e.g. loaded from gbin) and
    `LazyCalibrationLibrary` (lazy, HDF5-backed) satisfy this, so `SourceUpdate` can accept either
    without depending on how the calibration data is actually stored.
    """

    model: InstrumentModel

    def get_calibration(self, obmt: int, fov: Fov, row: CcdRow, window_class: XpWindowClass, gate: CcdGate) \
            -> Calibration | None: ...

    def get_calibration_for_epoch_spectrum(self, epoch_spectrum: EpochSpectrum) -> Calibration | None: ...


@dataclass
class CalibrationLibrary:
    """
    Collection of instrument Calibration units for one photometer, together with the
    InstrumentModel used to evaluate them.
    """
    xp: XpType
    model: InstrumentModel
    calibrations: list[Calibration] = field(default_factory=list)

    def get_calibration(self, obmt: int, fov: Fov, row: CcdRow, window_class: XpWindowClass, gate: CcdGate) -> (
            Calibration | None):
        """Select the calibration unit valid for the given obmt and matching the given
        fov/row/window class/gate.

        Args:
            obmt (int): Time value compared directly with the stored validity bounds.
            fov (Fov): Field-of-view selector.
            row (CcdRow): CCD-row selector.
            window_class (XpWindowClass): Window-class selector.
            gate (CcdGate): Gate selector.

        Returns:
            Calibration or None: First entry in calibrations satisfying every
            selector and obmt_min <= obmt < obmt_max. None indicates no match.
            Overlapping matches are resolved by their order in the stored list.
        """
        for calibration in self.calibrations:
            if (calibration.obmt_min <= obmt < calibration.obmt_max and calibration.fov == fov and
                    calibration.row == row and calibration.window_class == window_class and calibration.gate == gate):
                return calibration
        return None

    def get_calibration_for_epoch_spectrum(self, epoch_spectrum: EpochSpectrum) -> Calibration | None:
        """Select the calibration unit applicable to an epoch spectrum, deriving
        obmt/fov/row from its transit id.

        Args:
            epoch_spectrum (EpochSpectrum): Supplies transit_id, window_class and gate.
                Existing transit-ID helpers decode the time, field of view and CCD row.

        Returns:
            Calibration or None: Result of get_calibration with those selectors.
        """
        return self.get_calibration(obmt=decode_obmt(epoch_spectrum.transit_id),
                                    fov=decode_fov(epoch_spectrum.transit_id),
                                    row=decode_row(epoch_spectrum.transit_id),
                                    window_class=epoch_spectrum.window_class,
                                    gate=epoch_spectrum.gate)
