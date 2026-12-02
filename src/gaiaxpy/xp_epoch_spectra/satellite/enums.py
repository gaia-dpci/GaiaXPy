from __future__ import annotations

from enum import IntEnum


class XpType(IntEnum):
    """
    Photometer, BP or RP. Value matches the raw byte encoding used in the gbin data.
    """
    BP = 0
    RP = 1


class Fov(IntEnum):
    """
    Field of View. Value matches the raw byte encoding used in the gbin data.
    """
    PRECEDING = 0
    FOLLOWING = 1


class CcdRow(IntEnum):
    """
    CCD row (1-7). Value matches the raw encoding used in the internal gbin data and in
    the transit id (reference implementation use a 1-7 raw value, not a 0-6 ordinal).
    """
    ROW1 = 1
    ROW2 = 2
    ROW3 = 3
    ROW4 = 4
    ROW5 = 5
    ROW6 = 6
    ROW7 = 7


class XpWindowClass(IntEnum):
    """
    XP window class. Value matches the raw byte encoding used in the internal gbin data.
    """
    ONE_D = 0
    TWO_D = 1


class CcdGate(IntEnum):
    """
    CCD gate. Value matches the raw byte encoding used in the internal gbin data
    (ordinal position in Gate05/Gate07/Gate09/Gate11/None).
    """
    GATE05 = 0
    GATE07 = 1
    GATE09 = 2
    GATE11 = 3
    NONE = 4
