from __future__ import annotations

from dataclasses import dataclass

from gaiaxpy.xp_epoch_spectra.calibration.lsq_solution import LsqSolution
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, CcdRow, Fov, XpWindowClass


@dataclass(frozen=True, eq=False)
class Calibration:
    """
    One internal instrument calibration unit: the LSQ-fitted parameters of the instrument model,
    valid for a given photometer/CCD/FoV/window class/gate combination and OBMT validity range.
    Refer to Section 3 of 'De Angeli, F., et al. (2026). Gaia Data Release 4: The BP/RP
    low-resolution spectral data'.

    Args:
        obmt_min: minimum OBMT of the validity range (inclusive)
        obmt_max: maximum OBMT of the validity range (exclusive)
        fov: applicable Field of View
        row: applicable CCD row
        window_class: applicable window class
        gate: applicable gate
        solution: LSQ solution containing the fitted parameters
    """
    obmt_min: int
    obmt_max: int
    fov: Fov
    row: CcdRow
    window_class: XpWindowClass
    gate: CcdGate
    solution: LsqSolution
