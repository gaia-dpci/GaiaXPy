from gaiaxpy.xp_epoch_spectra import CcdGate, CcdRow, Fov, XpType, XpWindowClass


def test_xp_type_byte_values() -> None:
    assert XpType.BP == 0
    assert XpType.RP == 1


def test_fov_byte_values() -> None:
    assert Fov.PRECEDING == 0
    assert Fov.FOLLOWING == 1


def test_ccd_row_matches_raw_row_number() -> None:
    assert CcdRow.ROW1 == 1
    assert CcdRow.ROW7 == 7


def test_window_class_byte_values() -> None:
    assert XpWindowClass.ONE_D == 0
    assert XpWindowClass.TWO_D == 1


def test_gate_ordinal_values() -> None:
    assert [g.value for g in CcdGate] == [0, 1, 2, 3, 4]
    assert CcdGate.NONE == 4
