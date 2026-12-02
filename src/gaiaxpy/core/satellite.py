"""
satellite.py
====================================
Module to hold satellite-related constants.
"""

from collections import namedtuple

# Satellite-related parameters
TELESCOPE_PUPIL_AREA = 0.7278

WLRange = namedtuple('WLRange', 'low high')

# Wavelength range covered by the BP spectrum
BP_WL_DR3 = WLRange(330, 643)
# Wavelength range covered by the RP spectrum
RP_WL_DR3 = WLRange(635, 1020)

# Wavelength range in DR4
BP_WL_DR4 = WLRange(336, 642)
RP_WL_DR4 = WLRange(634, 1020)

# Bands
Bands = namedtuple('Bands', 'bp rp')
BANDS = Bands('bp', 'rp')
