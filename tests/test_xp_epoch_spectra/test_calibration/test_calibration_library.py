import numpy as np

from gaiaxpy.xp_epoch_spectra import (Calibration, CalibrationLibrary, CcdGate, CcdRow, EpochSpectrum, Fov,
                                      InstrumentModel, LsqSolution, XpType, XpWindowClass)


def _calibration(obmt_min: int, obmt_max: int, row: CcdRow = CcdRow.ROW5) -> Calibration:
    return Calibration(
        obmt_min=obmt_min,
        obmt_max=obmt_max,
        fov=Fov.FOLLOWING,
        row=row,
        window_class=XpWindowClass.TWO_D,
        gate=CcdGate.NONE,
        solution=LsqSolution(degrees_of_freedom=1, number_of_parameters=1, number_of_measurements=10,
                             number_of_rejected_measurements=0, standard_deviation=0.01, chi_squared=1.0,
                             parameters=np.ones(1))
    )


def test_get_calibration_selects_matching_obmt_range(instrument_model: InstrumentModel) -> None:
    early = _calibration(obmt_min=0, obmt_max=1000)
    late = _calibration(obmt_min=1000, obmt_max=2000)
    library = CalibrationLibrary(xp=XpType.BP, model=instrument_model, calibrations=[early, late])

    assert library.get_calibration(500, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE) is early
    assert library.get_calibration(1500, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE) is late


def test_get_calibration_returns_none_when_no_match(instrument_model: InstrumentModel) -> None:
    library = CalibrationLibrary(xp=XpType.BP, model=instrument_model, calibrations=[_calibration(0, 1000)])

    assert library.get_calibration(2000, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE) is None
    assert library.get_calibration(500, Fov.PRECEDING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE) is None
    assert library.get_calibration(500, Fov.FOLLOWING, CcdRow.ROW1, XpWindowClass.TWO_D, CcdGate.NONE) is None


def test_get_calibration_for_epoch_spectrum(
        epoch_spectrum: EpochSpectrum, calibration_library: CalibrationLibrary, calibration: Calibration
) -> None:
    assert calibration_library.get_calibration_for_epoch_spectrum(epoch_spectrum) is calibration
