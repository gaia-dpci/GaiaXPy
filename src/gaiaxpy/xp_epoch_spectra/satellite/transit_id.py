from __future__ import annotations

from gaiaxpy.xp_epoch_spectra.satellite.enums import CcdRow, Fov

_BIT_OFFSET_OBMT50 = 5
_OBMT_50_MASK = 0x003FFFFFFFFFF000
_OBMT50_TO_OBMT = 50
_BIT_OFFSET_FOV = 15
_BIT_OFFSET_CCDROW = 12


# Direct port of util.satellite.TransitIds (Java reference implementation). Python's `>>` is
# arithmetic/sign-extending for negative ints, same as Java's `>>`, so transit ids (Java `long`,
# which can be negative) decode identically without any extra masking to a fixed bit width.


def obmt50(transit_id: int) -> int:
    """
    Args:
        transit_id: Gaia transit id

    Returns:
        OBMT in units of 1/50th of a revolution
    """
    return (transit_id >> _BIT_OFFSET_OBMT50) & _OBMT_50_MASK


def obmt(transit_id: int) -> int:
    """
    Args:
        transit_id: Gaia transit id

    Returns:
        OBMT (onboard mission time)
    """
    return _OBMT50_TO_OBMT * obmt50(transit_id)


def fov(transit_id: int) -> Fov:
    """
    Args:
        transit_id: Gaia transit id

    Returns:
        Field of View the transit was observed in
    """
    return Fov((transit_id >> _BIT_OFFSET_FOV) & 0x01)


def row(transit_id: int) -> CcdRow:
    """
    Args:
        transit_id: Gaia transit id

    Returns:
        CCD row the transit was observed in
    """
    return CcdRow((transit_id >> _BIT_OFFSET_CCDROW) & 0x07)
