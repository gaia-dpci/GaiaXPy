"""Copy decoded GBIN calibration records into the package data containers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gaiaxpy.xp_epoch_spectra.calibration.calibration import Calibration
from gaiaxpy.xp_epoch_spectra.calibration.calibration_library import CalibrationLibrary
from gaiaxpy.xp_epoch_spectra.calibration.instrument_model import InstrumentModel
from gaiaxpy.xp_epoch_spectra.calibration.lsq_solution import LsqSolution
from gaiaxpy.xp_epoch_spectra.satellite import CcdGate, CcdRow, Fov, XpType, XpWindowClass


def _load_calibration_libraries(path: str | Path) -> dict[XpType, CalibrationLibrary]:
    """
    Load the internal instrument calibration libraries (one per photometer) from a gbin file.

    Requires the internal private GbinReader package, which is not published. This function is
    intended for internal use.

    Args:
        path: path to the gbin file containing the FluxAndLsfCalibrations records

    Returns:
        a CalibrationLibrary per photometer
    """
    try:
        from GbinReader import read_gbin
    except ImportError as exc:
        raise ImportError('Reading calibration gbin files requires the GbinReader package, which is not published ' \
                          'anywhere pip can reach. Install it locally from its checkout, e.g. `pip install ' \
                          '/path/to/PythonGbinReader`.') from exc

    libraries: dict[XpType, CalibrationLibrary] = {}
    reader = read_gbin(str(path))
    try:
        for record in reader:
            xp = XpType(record.xp)
            model = _build_instrument_model(record)
            calibrations = [_convert_calibration(c) for c in record.calibrations]
            libraries[xp] = CalibrationLibrary(xp=xp, model=model, calibrations=calibrations)
    finally:
        reader.close()
    return libraries


def _build_instrument_model(record: Any) -> InstrumentModel:
    """Construct an InstrumentModel from the decoded record fields.

    Args:
        record (object): Calibration-library record with the expected model fields.

    Returns:
        InstrumentModel: The copied model configuration. Stored array fields
        are converted to floating-point NumPy arrays.
    """
    return InstrumentModel(
        n_neighbour_samples_per_side=record.nNeighbourSamplesPerSide,
        neighbour_sample_location_in_sample_width=np.asarray(list(record.neighbourSampleLocation), dtype=float),
        neighbour_basis_knots=np.asarray(list(record.neighbourBasesKnots), dtype=float),
        al_basis_knots=np.asarray(list(record.alBasesKnots), dtype=float),
        al_basis_order=record.alBasesOrder,
        ref_pwl=record.refPwl,
        ac_polynomial_degree=record.acPolynomialDeg,
        ref_ac_coord=record.refAcCoord,
        al_flux_loss_ce_polynomial_degree=record.alFluxLossCePolynomialDeg,
        ac_flux_loss_ce_polynomial_degree=record.acFluxLossCePolynomialDeg,
        ac_flux_loss_ac_rate_polynomial_degree=record.acFluxLossAcRatePolynomialDeg,
        ac_ce_clamping_min=record.acCeClampingMin,
        ac_ce_clamping_max=record.acCeClampingMax
    )


def _convert_calibration(record: Any) -> Calibration:
    """Copy one decoded calibration and its solution fields into containers.

    Args:
        record (object): Calibration record with selector, time-bound and solution
            attributes.

    Returns:
        Calibration: Object retaining the record's solution statistics, parameter
        and formal-error arrays. Enum selectors are converted to package types.
    """
    solution = record.solution
    return Calibration(
        obmt_min=record.obmtMin,
        obmt_max=record.obmtMax,
        fov=Fov(record.fov),
        row=CcdRow(record.row),
        window_class=XpWindowClass(record.windowClass),
        gate=CcdGate(record.gate),
        solution=LsqSolution(
            degrees_of_freedom=solution.degreesOfFreedom,
            number_of_parameters=solution.numberOfParameters,
            number_of_measurements=solution.numberOfMeasurements,
            number_of_rejected_measurements=solution.numberOfRejectedMeasurements,
            standard_deviation=solution.standardDeviation,
            chi_squared=solution.chiSquared,
            parameters=np.asarray(list(solution.parameters), dtype=float),
            formal_errors=np.asarray(list(solution.formalErrors), dtype=float)
        )
    )
