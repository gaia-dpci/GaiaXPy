from gaiaxpy.xp_epoch_spectra import Calibration, CcdGate, CcdRow, Fov, XpWindowClass


def test_calibration_fields(calibration: Calibration) -> None:
    assert calibration.fov == Fov.FOLLOWING
    assert calibration.row == CcdRow.ROW5
    assert calibration.window_class == XpWindowClass.TWO_D
    assert calibration.gate == CcdGate.NONE
    assert calibration.obmt_min < calibration.obmt_max
