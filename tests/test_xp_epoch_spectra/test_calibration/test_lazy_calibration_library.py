from pathlib import Path

import numpy as np
import pytest

from gaiaxpy.xp_epoch_spectra import (Calibration, CalibrationLibrary, CalibrationSource, CcdGate, CcdRow,
                                      EpochSpectrum, Fov, InstrumentModel, LazyCalibrationLibrary, LsqSolution, XpType,
                                      XpWindowClass, write_calibration_libraries_hdf5)


def _make_calibration(instrument_model: InstrumentModel, obmt_min: int, obmt_max: int, fov: Fov = Fov.FOLLOWING,
                      row: CcdRow = CcdRow.ROW5, window_class: XpWindowClass = XpWindowClass.TWO_D,
                      gate: CcdGate = CcdGate.NONE, value: float = 1.0, ) -> Calibration:
    n_params = instrument_model.neighbour_bases.n_bases * instrument_model.al_bases.n_bases
    return Calibration(
        obmt_min=obmt_min,
        obmt_max=obmt_max,
        fov=fov,
        row=row,
        window_class=window_class,
        gate=gate,
        solution=LsqSolution(degrees_of_freedom=n_params, number_of_parameters=n_params,
                             number_of_measurements=n_params * 10, number_of_rejected_measurements=1,
                             standard_deviation=0.02, chi_squared=2.0, parameters=np.full(n_params, value))
    )


@pytest.fixture
def hdf5_path(tmp_path: Path, instrument_model: InstrumentModel) -> Path:
    calibrations = [
        _make_calibration(instrument_model, obmt_min=0, obmt_max=1000, value=1.0),
        _make_calibration(instrument_model, obmt_min=1000, obmt_max=2000, value=2.0),
        # Covers epoch_spectrum's (synthetic) obmt, in the same group, contiguous with the above.
        _make_calibration(instrument_model, obmt_min=2000, obmt_max=10_000_000_000, value=4.0),
        # A different (fov, row, window_class, gate) group.
        _make_calibration(instrument_model, obmt_min=0, obmt_max=10_000_000_000, row=CcdRow.ROW1, value=3.0),
    ]
    library = CalibrationLibrary(xp=XpType.BP, model=instrument_model, calibrations=calibrations)
    path = tmp_path / 'calibrations.h5'
    write_calibration_libraries_hdf5({XpType.BP: library}, path)
    return path


def test_satisfies_calibration_source_protocol(hdf5_path: Path) -> None:
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        assert isinstance(lazy, CalibrationSource)


def test_get_calibration_selects_matching_obmt_range(hdf5_path: Path) -> None:
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        early = lazy.get_calibration(500, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE)
        late = lazy.get_calibration(1500, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE)

        assert early is not None and late is not None
        np.testing.assert_array_equal(early.solution.parameters, 1.0)
        np.testing.assert_array_equal(late.solution.parameters, 2.0)
        assert early.obmt_min == 0 and early.obmt_max == 1000
        assert late.obmt_min == 1000 and late.obmt_max == 2000


def test_get_calibration_returns_none_when_no_match(hdf5_path: Path) -> None:
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        assert lazy.get_calibration(20_000_000_000, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D,
                                    CcdGate.NONE) is None
        assert lazy.get_calibration(500, Fov.PRECEDING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE) is None
        assert lazy.get_calibration(500, Fov.FOLLOWING, CcdRow.ROW2, XpWindowClass.TWO_D, CcdGate.NONE) is None


def test_different_groups_do_not_interfere(hdf5_path: Path) -> None:
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        row1 = lazy.get_calibration(1500, Fov.FOLLOWING, CcdRow.ROW1, XpWindowClass.TWO_D, CcdGate.NONE)
        assert row1 is not None
        np.testing.assert_array_equal(row1.solution.parameters, 3.0)


def test_solution_scalars_round_trip(hdf5_path: Path) -> None:
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        calibration = lazy.get_calibration(500, Fov.FOLLOWING, CcdRow.ROW5, XpWindowClass.TWO_D, CcdGate.NONE)
        assert calibration is not None
        assert calibration.solution.number_of_rejected_measurements == 1
        assert calibration.solution.standard_deviation == pytest.approx(0.02)
        assert calibration.solution.chi_squared == pytest.approx(2.0)


def test_get_calibration_for_epoch_spectrum(hdf5_path: Path, epoch_spectrum: EpochSpectrum) -> None:
    # epoch_spectrum's synthetic transit id decodes to fov=FOLLOWING, row=ROW5 (see conftest.py),
    # with obmt=2528256000, which falls in the third (2000, 1e10) calibration.
    with LazyCalibrationLibrary(hdf5_path, XpType.BP) as lazy:
        calibration = lazy.get_calibration_for_epoch_spectrum(epoch_spectrum)
        assert calibration is not None
        np.testing.assert_array_equal(calibration.solution.parameters, 4.0)
