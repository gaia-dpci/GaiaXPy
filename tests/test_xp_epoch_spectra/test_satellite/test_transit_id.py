from gaiaxpy.xp_epoch_spectra import CcdRow, Fov
from gaiaxpy.xp_epoch_spectra.satellite import fov, obmt, obmt50, row

# Hand-encoded transit id: obmt50 = 12345 * 4096 (must be a multiple of 4096, the lowest bit used
# by the obmt50 field once shifted back into the transit id), fov=FOLLOWING, row=ROW5. See
# gaiaxpy.xp_epoch_spectra.satellite.transit_id for the bit layout (OBMT_50_MASK covers bits 12-53 of the
# id right-shifted by 5, so obmt50's own lowest usable bit in the id itself is bit 17).
_OBMT50_VALUE = 12345 * 4096
_FOV_VALUE = 1
_ROW_VALUE = 5
TRANSIT_ID = (_OBMT50_VALUE << 5) | (_FOV_VALUE << 15) | (_ROW_VALUE << 12)


def test_obmt50_round_trip() -> None:
    assert obmt50(TRANSIT_ID) == _OBMT50_VALUE


def test_obmt_round_trip() -> None:
    assert obmt(TRANSIT_ID) == 50 * _OBMT50_VALUE


def test_fov_round_trip() -> None:
    assert fov(TRANSIT_ID) == Fov.FOLLOWING


def test_row_round_trip() -> None:
    assert row(TRANSIT_ID) == CcdRow.ROW5
