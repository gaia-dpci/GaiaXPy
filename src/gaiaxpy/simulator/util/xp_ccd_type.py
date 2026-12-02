"""Identify the two photometers inside simulator model calculations."""
from enum import Enum


class XpCcdType(Enum):
    """Provide the internal BP and RP identifiers used by instrument models."""
    BP = 'BP'
    RP = 'RP'

    def __str__(self):
        """Return the uppercase photometer name, 'BP' or 'RP'."""
        return self.name
